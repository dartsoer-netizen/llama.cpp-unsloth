#include "llama-moe-lru.h"
#include "llama.h"

#include "llama-model-loader.h"
#include "llama-model.h"
#include "llama-impl.h"

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <unordered_map>
#include <stdexcept>

bool llama_moe_lru::init_model_overrides(llama_model_loader & ml, const std::vector<llama_device> & devices,
                                     std::vector<llama_model_tensor_buft_override> & storage, int n_slot, int n_expert_used) {
    if (n_slot <= 0) {
        return false; // LRU disabled, keep the overrides as-is
    }

    if (n_slot < n_expert_used) {
        LLAMA_LOG_WARN("llama_moe_lru: %d slots cannot hold the %d experts of one token, expert weights stay unpinned\n", n_slot, n_expert_used);
        return false;
    }

    // the same device order as the pools: the first GPU that runs the LRU ops
    ggml_backend_buffer_type_t pinned_buft = nullptr;
    for (const auto & d : devices) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(d.dev, &props);
        if (props.type != GGML_BACKEND_DEVICE_TYPE_GPU || !backend_supports(d.dev)) {
            continue;
        }
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(d.dev);
        if (host && host != ggml_backend_cpu_buffer_type()) {
            pinned_buft = host;
            break;
        }
    }
    if (!pinned_buft) {
        LLAMA_LOG_WARN("llama_moe_lru: no GPU device with a pinned host buffer type (%zu devices)\n", devices.size());
        return false; // no GPU backend with a pinned host buffer in this build
    }

    const llama_model_tensor_buft_override * cur = ml.tensor_buft_overrides;
    if (!cur) {
        LLAMA_LOG_WARN("llama_moe_lru: no tensor buffer type overrides, expert weights cannot be pinned\n");
        return false;
    }

    std::vector<llama_model_tensor_buft_override> & transformed = storage;
    transformed.clear();
    int n_pinned = 0;
    for (const auto * o = cur; o->pattern != nullptr; ++o) {
        transformed.push_back(*o);
        if (o->buft == ggml_backend_cpu_buffer_type() && strstr(o->pattern, "exps") != nullptr) {
            transformed.back().buft = pinned_buft;
            n_pinned++;
        }
    }
    if (n_pinned == 0) {
        LLAMA_LOG_WARN("llama_moe_lru: no CPU expert override to redirect to %s\n", ggml_backend_buft_name(pinned_buft));
        return false;
    }

    transformed.push_back({ nullptr, nullptr });
    ml.tensor_buft_overrides = transformed.data();
    LLAMA_LOG_INFO("llama_moe_lru: %d expert weight override(s) redirected to the pinned host buffer\n", n_pinned);
    return true;
}

bool llama_moe_lru::backend_supports(ggml_backend_dev_t dev) {
    // capability probe: excludes GPU backends without LRU kernels
    // (e.g. Vulkan)
    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
    ggml_context_ptr ctx(ggml_init(ip));
    if (!ctx) {
        return false;
    }
    ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 1);
    ggml_tensor * st  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    ggml_tensor * dec  = ggml_lru_decide(ctx.get(), ids, st, 1, 1);
    ggml_tensor * src  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 4, 1, 1);
    ggml_tensor * pool = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 4, 1, 1);
    ggml_tensor * fill = ggml_lru_fill(ctx.get(), ggml_view_1d(ctx.get(), dec, 3, 0), src, pool);
    return ggml_backend_dev_supports_op(dev, dec) && ggml_backend_dev_supports_op(dev, fill);
}

llama_moe_lru::llama_moe_lru(const llama_model & model, const std::vector<ggml_backend_t> & gpu_backends, int n_slot, size_t reserve) {
    std::unordered_map<ggml_backend_dev_t, ggml_backend_t> backend_of;
    for (ggml_backend_t b : gpu_backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        if (dev) {
            backend_of[dev] = b;
        }
    }
    if (backend_of.empty()) {
        throw std::runtime_error("llama_moe_lru: no GPU backends given");
    }

    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(gpu_backends.front()));

    const int64_t n_expert = model.hparams.n_expert;
    // only n_expert distinct experts exist
    n_slot = (int) std::min<int64_t>(n_slot, n_expert);
    const int64_t n_used_h = model.hparams.n_expert_used();
    const int64_t n_layer_tot = model.hparams.n_layer();

    const int max_batch = (int) (n_slot / n_used_h);
    if (max_batch < 1) {
        throw std::runtime_error("llama_moe_lru: pool too small for one token's experts");
    }

    std::vector<int> pooled_ids;
    std::vector<ggml_backend_buffer_type_t> pending_buft;
    // looped models (e.g. inkling2_loop) share the physical layer tensors between graph layers: one pool per physical layer
    std::unordered_map<const void *, int> pool_of_down; // keyed on the data: host weight views of a shared layer are distinct tensors
    layer_to_pool.assign(n_layer_tot, -1);
    for (int il = 0; il < (int) n_layer_tot; il++) {
        const ggml_tensor * up = model.layers[il].ffn_gate_up_exps ? model.layers[il].ffn_gate_up_exps : model.layers[il].ffn_up_exps;
        const ggml_tensor * down = model.layers[il].ffn_down_exps;
        if (!up || !down) continue;
        if (model.layers[il].ffn_gate_up_exps && (model.layers[il].ffn_up_exps || model.layers[il].ffn_gate_exps)) {
            throw std::runtime_error("llama_moe_lru: layer has both merged gate_up and separate gate/up experts");
        }
        if (auto it = pool_of_down.find(down->data); down->data && it != pool_of_down.end()) {
            layer_to_pool[il] = it->second;
            continue;
        }
        if (up->buffer && ggml_backend_buffer_is_host(up->buffer)) {
            if (!up->data) {
                throw std::runtime_error("llama_moe_lru: expert weights not mapped");
            }
            if (ggml_backend_buffer_get_type(up->buffer) != host_buft) {
                throw std::runtime_error("llama_moe_lru: expert weights are host but not pinned "
                                         "(use --n-cpu-moe or -ot with --moe-lru-slots and a non-lazy load mode)");
            }
            pool_of_down[down->data] = (int) pooled_ids.size();
            layer_to_pool[il] = (int) pooled_ids.size();
            pooled_ids.push_back(il);
            ggml_backend_dev_t cdev = nullptr;
            const ggml_tensor * gate_inp = model.layers[il].ffn_gate_inp;
            if (gate_inp && gate_inp->buffer) {
                cdev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(gate_inp->buffer));
            }
            if (!backend_of.count(cdev)) {
                cdev = backend_of.begin()->first;
            }
            pending_buft.push_back(ggml_backend_dev_buffer_type(cdev));
        }
    }
    if (pooled_ids.empty()) {
        throw std::runtime_error("llama_moe_lru: no layers with host-side expert weights");
    }

    this->n_layers = (int) pooled_ids.size();
    this->n_slot = n_slot;
    this->n_expert = n_expert;

    layers.resize(this->n_layers);

    for (int li = 0; li < this->n_layers; li++) {
        const int il = pooled_ids[li];
        per_layer & L = layers[li];
        L.buft = pending_buft[li];

        ggml_tensor * exps[N_KIND] = {
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_down_exps,
            model.layers[il].ffn_gate_up_exps,
        };
        for (int k = 0; k < N_KIND; k++) {
            if (!exps[k]) {
                continue;
            }
            if (!exps[k]->data || !exps[k]->buffer || ggml_backend_buffer_get_type(exps[k]->buffer) != host_buft) {
                throw std::runtime_error("llama_moe_lru: expert tensor unmapped or not in pinned host memory");
            }
            GGML_ASSERT(ggml_is_contiguous(exps[k]));
            L.exps[k] = exps[k];
        }

        // alias tensors over the model's scales are kept in their own context: they are not allocated here
        ggml_context_ptr actx(ggml_init({ N_KIND * ggml_tensor_overhead(), nullptr, true }));
        for (int k = 0; k < N_KIND; k++) {
            if (!exps[k]) {
                continue;
            }
            if (model.w_scales.get_input(exps[k]) != nullptr) {
                throw std::runtime_error("llama_moe_lru: expert input scales are not supported");
            }
            ggml_tensor * sc = model.w_scales.get(exps[k]);
            if (!sc) {
                continue;
            }
            if (ggml_nelements(sc) == 1) {
                L.scale_one[k] = sc;
                continue;
            }
            const int last = ggml_n_dims(sc) - 1;
            if (sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || last > 1 || sc->ne[last] != n_expert || !sc->data || !sc->buffer) {
                throw std::runtime_error(format("llama_moe_lru: unsupported expert scale %s", sc->name));
            }
            // the fill kernel reads the scale from the GPU: it must be in device or pinned host memory
            if (ggml_backend_buffer_is_host(sc->buffer) && ggml_backend_buffer_get_type(sc->buffer) != host_buft) {
                throw std::runtime_error(format("llama_moe_lru: expert scale %s is not in pinned host memory", sc->name));
            }
            const int64_t per = ggml_nelements(sc) / n_expert;
            ggml_tensor * a = ggml_new_tensor_3d(actx.get(), GGML_TYPE_F32, per, 1, n_expert);
            a->data   = sc->data;
            a->buffer = sc->buffer;
            L.scale_src[k]  = a;
            L.scale_orig[k] = sc;
            L.scale_per[k]  = per;
        }
        alias_ctxs.emplace_back(std::move(actx));
    }

    this->n_slot_max = n_slot;
    this->n_slot_min = (int) n_used_h;
    this->reserve    = reserve;
    this->dev        = ggml_backend_buft_get_device(layers[0].buft);
    acc_ids.assign(this->n_layers, 0);
    acc_fills.assign(this->n_layers, 0);

    if (!alloc_pools()) {
        throw std::runtime_error("llama_moe_lru: pool alloc failed");
    }

    size_t pool_bytes = 0;
    for (const auto & b : bufs) {
        pool_bytes += ggml_backend_buffer_get_size(b.get());
    }
    LLAMA_LOG_INFO("llama_moe_lru: %d pooled layers (%d graph layers) x %d slots, %d experts, topk %lld, "
                   "max verification batch %d, %.2f GiB\n",
                   this->n_layers, n_mapped(), n_slot, (int) n_expert, (long long) n_used_h, max_batch,
                   pool_bytes / 1073741824.0);
    if (reserve > 0) {
        LLAMA_LOG_INFO("llama_moe_lru: pools shrink below %zu MiB free on %s (%.1f MiB per slot)\n",
                       reserve / 1048576, ggml_backend_dev_name(dev), slot_bytes / 1048576.0);
    }
}

llama_moe_lru::~llama_moe_lru() = default;

bool llama_moe_lru::alloc_pools() {
    slot_bytes = 0;
    for (int li = 0; li < n_layers; li++) {
        per_layer & L = layers[li];

        ggml_context_ptr pctx(ggml_init({ (2 * N_KIND + 1) * ggml_tensor_overhead(), nullptr, true }));
        for (int k = 0; k < N_KIND; k++) {
            if (L.exps[k]) {
                L.pool[k] = ggml_new_tensor_3d(pctx.get(), L.exps[k]->type, L.exps[k]->ne[0], L.exps[k]->ne[1], n_slot);
            }
            if (L.scale_src[k]) {
                L.scale_pool[k] = ggml_new_tensor_3d(pctx.get(), GGML_TYPE_F32, L.scale_per[k], 1, n_slot);
            }
        }
        L.state = ggml_new_tensor_1d(pctx.get(), GGML_TYPE_I32, n_expert + 2 * (int64_t) n_slot + 3);

        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(pctx.get(), L.buft);
        if (!b) {
            LLAMA_LOG_WARN("llama_moe_lru: pool %d alloc with %d slots on %s failed\n", li, n_slot, ggml_backend_buft_name(L.buft));
            free_pools();
            return false;
        }
        slot_bytes += ggml_backend_buffer_get_size(b) / n_slot;
        bufs.emplace_back(b);
        pool_ctxs.emplace_back(std::move(pctx));

        // owner = -1, slot owner = -1, last_use = 0, tick = 1, stats = 0
        const int64_t n_state = n_expert + 2 * (int64_t) n_slot + 3;
        std::vector<int32_t> h(n_state, -1);
        for (int64_t i = n_expert + n_slot; i < n_expert + 2 * n_slot; i++) h[i] = 0;
        h[n_expert + 2 * n_slot]     = 1;
        h[n_expert + 2 * n_slot + 1] = 0;
        h[n_expert + 2 * n_slot + 2] = 0;
        ggml_backend_tensor_set(L.state, h.data(), 0, h.size() * 4);
    }
    return true;
}

void llama_moe_lru::free_pools() {
    // keep the stats of the pools that are freed
    for (int li = 0; li < n_layers && li < (int) bufs.size(); li++) {
        int32_t h[2];
        ggml_backend_tensor_get(layers[li].state, h, (n_expert + 2 * (int64_t) n_slot + 1) * 4, sizeof(h));
        acc_ids[li]   += h[0];
        acc_fills[li] += h[1];
    }
    for (auto & L : layers) {
        L.state = nullptr;
        for (int k = 0; k < N_KIND; k++) {
            L.pool[k]       = nullptr;
            L.scale_pool[k] = nullptr;
        }
    }
    bufs.clear();
    pool_ctxs.clear();
}

int llama_moe_lru::check_resize() {
    if (disabled || reserve == 0 || dev == nullptr || slot_bytes == 0 || n_check++ % 16 != 0) {
        return -1;
    }
    size_t free = 0;
    size_t total = 0;
    ggml_backend_dev_memory(dev, &free, &total);

    int n = n_slot;
    if (free < reserve) {
        // shrink past the reserve, so that the next small growth does not shrink again
        const size_t deficit = reserve + reserve / 4 - free;
        n = std::max(n_slot_min, n_slot - (int) ((deficit + slot_bytes - 1) / slot_bytes));
    } else if (n_slot < n_slot_max && free > 2 * reserve + slot_bytes) {
        n = std::min(n_slot_max, n_slot + (int) ((free - 2 * reserve) / slot_bytes));
    }
    return n != n_slot ? n : -1;
}

void llama_moe_lru::resize(int n) {
    const int n_prev = n_slot;
    free_pools();
    for (n_slot = n; ; n_slot = std::max(n_slot_min, n_slot / 2)) {
        if (alloc_pools()) {
            break;
        }
        if (n_slot == n_slot_min) {
            LLAMA_LOG_WARN("llama_moe_lru: no VRAM for %d slots, running without pools\n", n_slot);
            disabled = true;
            return;
        }
    }
    if (n_slot < n_prev) {
        LLAMA_LOG_WARN("llama_moe_lru: low VRAM, pools shrunk from %d to %d slots\n", n_prev, n_slot);
    } else {
        LLAMA_LOG_INFO("llama_moe_lru: pools grown from %d to %d slots\n", n_prev, n_slot);
    }
}


void llama_moe_lru::log_final_stats() {
    int64_t total_ids = 0, total_fills = 0;

    std::vector<int> pool_to_layer(n_layers, -1);
    for (int il = 0; il < (int) layer_to_pool.size(); il++) {
        if (layer_to_pool[il] >= 0 && pool_to_layer[layer_to_pool[il]] < 0) {
            pool_to_layer[layer_to_pool[il]] = il;
        }
    }

    for (int li = 0; li < n_layers; li++) {
        int64_t ids   = acc_ids[li];
        int64_t fills = acc_fills[li];
        if (layers[li].state) {
            int32_t h[2];
            ggml_backend_tensor_get(layers[li].state, h, (n_expert + 2 * (int64_t) n_slot + 1) * 4, sizeof(h));
            ids   += h[0];
            fills += h[1];
        }
        total_ids   += ids;
        total_fills += fills;
        if (ids > 0) {
            LLAMA_LOG_INFO("llama_moe_lru: layer %d: ids %lld fills %lld hit %.1f%%\n",
                           pool_to_layer[li], (long long) ids, (long long) fills, 100.0 * (1.0 - (double) fills / ids));
        }
    }
    if (total_ids > 0) {
        LLAMA_LOG_INFO("llama_moe_lru: final: %d layers, %lld ids, %lld fills, hit %.2f%%\n",
                       n_layers, (long long) total_ids, (long long) total_fills,
                       100.0 * (1.0 - (double) total_fills / total_ids));
    }
}

ggml_tensor * llama_moe_lru::scale_view(ggml_context * ctx, ggml_tensor * filled, int il, int kind) const {
    const ggml_tensor * sc = layers[layer_to_pool[il]].scale_orig[kind];
    GGML_ASSERT(sc != nullptr);
    return ggml_n_dims(sc) <= 1 ? ggml_reshape_1d(ctx, filled, n_slot) : ggml_reshape_2d(ctx, filled, sc->ne[0], n_slot);
}
