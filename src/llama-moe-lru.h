#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <vector>
#include <cstdint>

struct llama_model;
struct llama_device;
struct llama_model_tensor_buft_override;

// GPU-resident LRU expert pools, activated by --moe-lru-slots
struct llama_moe_lru {
    static constexpr int N_KIND = 4;
    static constexpr int NODES_PER_LAYER = 3 + 2 * N_KIND + N_KIND; // decide + 2 views, expert and scale fills, scale reshapes
    // a layer has either separate gate/up (gate optional) or a merged gate_up tensor; unused kinds are nullptr
    enum kind { KIND_GATE = 0, KIND_UP = 1, KIND_DOWN = 2, KIND_GATE_UP = 3 };

    // call before the expert tensors are created; storage must outlive the
    // loading phase
    static bool init_model_overrides(struct llama_model_loader & ml, const std::vector<llama_device> & devices,
                                     std::vector<llama_model_tensor_buft_override> & storage, int n_slot, int n_expert_used);

    static bool backend_supports(ggml_backend_dev_t dev);

    // n_slot is the maximum; with reserve > 0 the pools shrink while the device has less than reserve bytes free
    llama_moe_lru(const llama_model & model, const std::vector<ggml_backend_t> & gpu_backends, int n_slot, size_t reserve);
    ~llama_moe_lru();

    // call before each ubatch; returns the slot count to resize to, or -1 for no change
    int check_resize();
    // reallocates the pools with n slots (empty LRU state); the caller must synchronize first and rebuild the graph
    void resize(int n);

    // il is the model layer number
    bool pooled(int il) const { return !disabled && il >= 0 && il < (int) layer_to_pool.size() && layer_to_pool[il] >= 0; }
    int n_pooled() const { return n_layers; }
    // graph layers mapped to a pool; looped models visit the same physical layer (and pool) several times
    int n_mapped() const { int n = 0; for (int p : layer_to_pool) { n += p >= 0; } return n; }
    int n_slots() const { return n_slot; }

    void log_final_stats();

    // call only when pooled(il)
    ggml_tensor * state_get(int il) const { GGML_ASSERT(pooled(il)); return layers[layer_to_pool[il]].state; }
    ggml_tensor * pool_get(int il, int kind) const { GGML_ASSERT(pooled(il)); return layers[layer_to_pool[il]].pool[kind]; }
    ggml_tensor * exps_get(int il, int kind) const { GGML_ASSERT(pooled(il)); return layers[layer_to_pool[il]].exps[kind]; }
    // per-expert weight scales: scale_src aliases the model's scale as [per, 1, n_expert], scale_pool is [per, 1, n_slot] in VRAM
    // both nullptr when the weight has no scale; scale_one is set instead for a per-tensor scale, which needs no pooling
    ggml_tensor * scale_src_get (int il, int kind) const { GGML_ASSERT(pooled(il)); return layers[layer_to_pool[il]].scale_src[kind]; }
    ggml_tensor * scale_pool_get(int il, int kind) const { GGML_ASSERT(pooled(il)); return layers[layer_to_pool[il]].scale_pool[kind]; }
    ggml_tensor * scale_one_get (int il, int kind) const { GGML_ASSERT(pooled(il)); return layers[layer_to_pool[il]].scale_one[kind]; }
    // the model's scale shape with n_expert replaced by n_slot
    ggml_tensor * scale_view(ggml_context * ctx, ggml_tensor * filled, int il, int kind) const;

private:
    struct per_layer {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_tensor * pool[N_KIND] = {};   // [ne0, ne1, n_slot] in VRAM
        ggml_tensor * exps[N_KIND] = {};  // expert weights in pinned host memory, nullptr for unused kinds
        ggml_tensor * state = nullptr;     // i32, layout in ggml.h
        ggml_tensor * scale_src [N_KIND] = {};
        ggml_tensor * scale_pool[N_KIND] = {};
        ggml_tensor * scale_one [N_KIND] = {};
        ggml_tensor * scale_orig[N_KIND] = {}; // the model's scale tensor, for its shape
        int64_t scale_per[N_KIND] = {};        // scale values per expert
    };

    bool alloc_pools();
    void free_pools();

    int n_layers = 0, n_slot = 0, n_slot_max = 0, n_slot_min = 0;
    int64_t n_expert = 0;
    bool disabled = false;

    ggml_backend_dev_t dev = nullptr; // device whose free memory is checked
    size_t reserve = 0;
    size_t slot_bytes = 0;            // VRAM of one slot over all pools
    int64_t n_check = 0;

    // stats of the pools freed by a resize
    std::vector<int64_t> acc_ids, acc_fills;

    std::vector<int> layer_to_pool;

    std::vector<ggml_context_ptr> pool_ctxs; // per-layer pool/state tensor objects
    std::vector<ggml_context_ptr> alias_ctxs; // per-layer aliases of the model's scale tensors
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<per_layer> layers;
};
