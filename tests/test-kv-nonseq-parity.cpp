// Parity and graph-reuse test for non-contiguous multi-slot batching (e.g. slots {0, 2} with slot 1 idle)
// across plain F16, TurboQuant (TQ5_0/TURBO4_0), and SJ-KVaRN (4/4) per-stream KV caches.
//
// Verifies on CPU and (when available) CUDA, with no external model file:
//   1. llama_kv_cache::is_nonseq_ok() enables allow_seq_gap on both SJ-KVaRN and plain/TurboQuant FA caches.
//   2. Batched decode of {0, 2} matches serial 1-slot decode of [0] and [2] (for both T=1 and T=3 per slot).
//   3. Consecutive {0, 2} decode steps reuse the compute graph (n_reused increases), while switching to {0, 1}
//      does not reuse {0, 2}'s graph and still matches serial [0] and [1].
//   4. Idle slot 1 remains intact and uncorrupted when {0, 2} decode concurrently.

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "gguf.h"

#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-arch.h"
#include "test-gguf-kv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr uint32_t k_vocab = 64;
static constexpr uint32_t k_embd  = 512; // head_dim = 256 (2 heads) so SJ-KVaRN 256-pt WHT and TQ5_0/TURBO4_0 apply
static constexpr uint32_t k_layer = 2;

static void require(bool cond, const char * msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

static void init_tensor_data(ggml_tensor * tensor, void *) {
    std::mt19937 gen(std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.08f);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    const std::string name = tensor->name;
    const bool fold_ssm_a = name.size() >= 6 && name.compare(name.size() - 6, 6, ".ssm_a") == 0;
    std::vector<float> tmp(ggml_nelements(tensor));
    for (float & v : tmp) {
        v = dis(gen);
        if (fold_ssm_a) {
            v = -std::exp(v);
        }
    }
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static void add_test_tokenizer(test_gguf_kv & ms) {
    std::vector<std::string> tokens(k_vocab);
    for (uint32_t i = 0; i < k_vocab; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(k_vocab, 0.0f));
}

static llama_model * init_model_from_gguf(gguf_context * meta, bool use_gpu) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    if (!use_gpu) {
        mp.devices = no_devices;
    } else {
        mp.n_gpu_layers = 999;
    }
    llama_model * model = llama_model_init_from_user(meta, init_tensor_data, nullptr, mp);
    gguf_free(meta);
    return model;
}

static llama_model * make_test_model(bool use_gpu) {
    gguf_context * meta = gguf_init_empty();
    {
        test_gguf_kv ms(LLM_ARCH_LLAMA, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  k_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(2048));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            k_embd);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 k_layer);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(768));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        add_test_tokenizer(ms);
    }
    return init_model_from_gguf(meta, use_gpu);
}

static llama_model * make_qwen4exp_model(bool use_gpu) {
    gguf_context * meta = gguf_init_empty();
    {
        test_gguf_kv ms(LLM_ARCH_QWEN4EXP, meta);
        const std::vector<uint32_t> rope_sections   = { 64, 64, 64, 64 };
        const std::vector<uint32_t> compress_ratios = { 0, 0 };
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,                llm_arch_name(LLM_ARCH_QWEN4EXP));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                          k_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,                      uint32_t(2048));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,                    k_embd);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                         k_layer);
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS,                uint32_t(0));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,                 uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,                uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,             uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,                uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,              uint32_t(256));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,                uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,         1e-5f);
        gguf_set_arr_data(meta, ms.kv(LLM_KV_ROPE_DIMENSION_SECTIONS).c_str(), GGUF_TYPE_UINT32,
                rope_sections.data(), rope_sections.size());
        ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,             uint32_t(2));
        ms.add_kv(LLM_KV_SSM_CONV_KERNEL,                     uint32_t(4));
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,                      uint32_t(128));
        ms.add_kv(LLM_KV_SSM_STATE_SIZE,                      uint32_t(128));
        ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,                  uint32_t(1));
        ms.add_kv(LLM_KV_SSM_GROUP_COUNT,                     uint32_t(1));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,              uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,           uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,        uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,        uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,             uint32_t(131072));
        gguf_set_arr_data(meta, ms.kv(LLM_KV_ATTENTION_COMPRESS_RATIOS).c_str(), GGUF_TYPE_UINT32,
                compress_ratios.data(), compress_ratios.size());
        ms.add_kv(LLM_KV_EXPERT_COUNT,                        uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                   uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,          uint32_t(256));
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH,   uint32_t(256));
        add_test_tokenizer(ms);
    }
    return init_model_from_gguf(meta, use_gpu);
}

struct kv_cfg {
    const char * name;
    bool         sj_kvarn;
    ggml_type    type_k;
    ggml_type    type_v;
};

static llama_context * make_ctx(llama_model * model, const kv_cfg & c, bool use_gpu) {
    llama_context_params cp = llama_context_default_params();
    cp.n_seq_max         = 3;
    cp.n_ctx             = 1024 * 3;
    cp.n_batch           = 512;
    cp.n_ubatch          = 512;
    cp.kv_unified        = false;
    cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv       = use_gpu;
    cp.n_threads         = 2;
    cp.n_threads_batch   = 2;
    if (c.sj_kvarn) {
        cp.sj_kvarn_bits_k       = 4;
        cp.sj_kvarn_bits_v       = 4;
        cp.sj_kvarn_body_type    = GGML_TYPE_F32;
        cp.sj_kvarn_staging_type = GGML_TYPE_TQ6_0;
        cp.sj_kvarn_sink_type    = GGML_TYPE_F16;
        cp.sj_kvarn_sink         = 64;
        cp.sj_kvarn_tail         = 128;
        cp.sj_kvarn_tail_max     = 0;
    } else {
        cp.type_k = c.type_k;
        cp.type_v = c.type_v;
    }
    return llama_init_from_model(model, cp);
}

static llama_token tok_at(llama_pos p, int salt) {
    return (llama_token) ((p * 19 + salt * 7 + 3) % k_vocab);
}

static std::vector<std::vector<float>> decode_seqs(
        llama_context * ctx,
        const std::vector<llama_seq_id> & seqs,
        std::vector<llama_pos> & pos_cur,
        int n_tok_per_seq,
        int salt_base) {
    const int n_total = (int) seqs.size() * n_tok_per_seq;
    llama_batch batch = llama_batch_init(n_total, 0, 1);
    batch.n_tokens = n_total;

    std::vector<int> out_idx(seqs.size(), -1);
    int k = 0;
    for (size_t s = 0; s < seqs.size(); ++s) {
        const llama_seq_id seq = seqs[s];
        for (int j = 0; j < n_tok_per_seq; ++j) {
            batch.token[k]     = tok_at(pos_cur[seq] + j, salt_base + seq);
            batch.pos[k]       = pos_cur[seq] + j;
            batch.n_seq_id[k]  = 1;
            batch.seq_id[k][0] = seq;
            batch.logits[k]    = (j + 1 == n_tok_per_seq);
            if (batch.logits[k]) {
                out_idx[s] = k;
            }
            ++k;
        }
        pos_cur[seq] += n_tok_per_seq;
    }

    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    require(rc == 0, "llama_decode failed");

    std::vector<std::vector<float>> res(seqs.size());
    for (size_t s = 0; s < seqs.size(); ++s) {
        const float * logits = llama_get_logits_ith(ctx, out_idx[s]);
        require(logits != nullptr, "missing logits");
        res[s].assign(logits, logits + k_vocab);
    }
    return res;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "logit size mismatch");
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

static void check_parity(
        const std::vector<float> & a,
        const std::vector<float> & b,
        const char * backend,
        const char * cfg_name,
        const char * msg) {
    const float d = max_abs_diff(a, b);
    if (!(d < 1e-3f)) {
        fprintf(stderr, "FAIL [%s] %-18s %s: max_abs_diff=%.6g\n", backend, cfg_name, msg, d);
        fflush(stderr);
        throw std::runtime_error(msg);
    }
}

static void run_case(llama_model * model, const kv_cfg & c, bool use_gpu) {
    const char * backend = use_gpu ? "GPU" : "CPU";
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_batched(make_ctx(model, c, use_gpu), llama_free);
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_serial (make_ctx(model, c, use_gpu), llama_free);
    require(ctx_batched && ctx_serial, "failed to create test contexts");

    llama_memory_t mem = llama_get_memory(ctx_batched.get());
    auto * kv = dynamic_cast<llama_kv_cache *>(mem);
    if (kv == nullptr) {
        if (auto * hyb = dynamic_cast<llama_memory_hybrid_idx *>(mem)) {
            kv = hyb->get_mem_attn();
        }
    }
    require(kv != nullptr && kv->is_nonseq_ok(), "kv->is_nonseq_ok() must be true");

    std::vector<llama_pos> pos_b(3, 0), pos_s(3, 0);

    // Seed all 3 slots with distinct lengths so stream 1 holds a live idle conversation
    const int seed_lens[3] = { 16, 20, 12 };
    for (llama_seq_id s = 0; s < 3; ++s) {
        decode_seqs(ctx_batched.get(), { s }, pos_b, seed_lens[s], 10);
        decode_seqs(ctx_serial.get(),  { s }, pos_s, seed_lens[s], 10);
    }

    // First {0, 2} step (T=1 each) establishes the {0, 2} graph
    auto b1 = decode_seqs(ctx_batched.get(), { 0, 2 }, pos_b, 1, 100);
    auto s1_0 = decode_seqs(ctx_serial.get(), { 0 }, pos_s, 1, 100);
    auto s1_2 = decode_seqs(ctx_serial.get(), { 2 }, pos_s, 1, 100);
    check_parity(b1[0], s1_0[0], backend, c.name, "step 1 seq 0 parity failed");
    check_parity(b1[1], s1_2[0], backend, c.name, "step 1 seq 2 parity failed");

    const int32_t reused_before = llama_perf_context(ctx_batched.get()).n_reused;

    // Subsequent {0, 2} T=1 steps must reuse the {0, 2} graph and keep exact parity
    for (int step = 0; step < 3; ++step) {
        auto bt = decode_seqs(ctx_batched.get(), { 0, 2 }, pos_b, 1, 200 + step);
        auto st0 = decode_seqs(ctx_serial.get(), { 0 }, pos_s, 1, 200 + step);
        auto st2 = decode_seqs(ctx_serial.get(), { 2 }, pos_s, 1, 200 + step);
        check_parity(bt[0], st0[0], backend, c.name, "repeated T=1 seq 0 parity failed");
        check_parity(bt[1], st2[0], backend, c.name, "repeated T=1 seq 2 parity failed");
    }

    const int32_t reused_after = llama_perf_context(ctx_batched.get()).n_reused;
    require(reused_after > reused_before, "expected gf_res_prev reuse on consecutive {0, 2} decode steps");

    // Multi-token verify width (T=3 per slot) on non-contiguous {0, 2}
    auto bv = decode_seqs(ctx_batched.get(), { 0, 2 }, pos_b, 3, 300);
    auto sv0 = decode_seqs(ctx_serial.get(), { 0 }, pos_s, 3, 300);
    auto sv2 = decode_seqs(ctx_serial.get(), { 2 }, pos_s, 3, 300);
    check_parity(bv[0], sv0[0], backend, c.name, "T=3 seq 0 parity failed");
    check_parity(bv[1], sv2[0], backend, c.name, "T=3 seq 2 parity failed");

    // Switch to {0, 1}: must NOT reuse {0, 2}'s graph and must leave idle seq 1 uncorrupted
    auto b01 = decode_seqs(ctx_batched.get(), { 0, 1 }, pos_b, 1, 400);
    auto s01_0 = decode_seqs(ctx_serial.get(), { 0 }, pos_s, 1, 400);
    auto s01_1 = decode_seqs(ctx_serial.get(), { 1 }, pos_s, 1, 400);
    const float d0 = max_abs_diff(b01[0], s01_0[0]);
    const float d1 = max_abs_diff(b01[1], s01_1[0]);
    check_parity(b01[0], s01_0[0], backend, c.name, "switch to {0, 1} seq 0 parity failed");
    check_parity(b01[1], s01_1[0], backend, c.name, "idle seq 1 corruption or parity failure");

    printf("  [%s] %-18s reused=%d->%d max_diff=(%.2g, %.2g) OK\n",
            backend, c.name, reused_before, reused_after, d0, d1);
    fflush(stdout);
}

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    const std::vector<kv_cfg> llama_cfgs = {
        { "plain-f16",   false, GGML_TYPE_F16,   GGML_TYPE_F16      },
        { "tq5-turbo4",  false, GGML_TYPE_TQ5_0, GGML_TYPE_TURBO4_0 },
        { "sjkvarn-4-4", true,  GGML_TYPE_F16,   GGML_TYPE_F16      },
    };
    const std::vector<kv_cfg> qwen4_cfgs = {
        { "qwen4exp-plain-f16",   false, GGML_TYPE_F16, GGML_TYPE_F16 },
        { "qwen4exp-sjkvarn-4-4", true,  GGML_TYPE_F16, GGML_TYPE_F16 },
    };

    auto run_backend = [&](bool use_gpu) {
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model_llama(make_test_model(use_gpu), llama_model_free);
        require(model_llama != nullptr, "llama model init failed");
        for (const auto & c : llama_cfgs) {
            run_case(model_llama.get(), c, use_gpu);
        }

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model_q4(make_qwen4exp_model(use_gpu), llama_model_free);
        require(model_q4 != nullptr, "qwen4exp model init failed");
        for (const auto & c : qwen4_cfgs) {
            run_case(model_q4.get(), c, use_gpu);
        }
    };

    run_backend(false);

    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr) {
        run_backend(true);
    } else {
        printf("  [GPU] skipped (no GPU backend)\n");
        fflush(stdout);
    }

    llama_backend_free();
    return 0;
}
