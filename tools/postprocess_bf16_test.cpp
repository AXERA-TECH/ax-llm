#include "LLMPostprocess.hpp"
#include "ax_model_runner/ax_model_runner.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void test_kv_cache_tensor_name()
{
    assert(is_kv_cache_tensor_name("K_cache"));
    assert(is_kv_cache_tensor_name("V_cache"));
    assert(is_kv_cache_tensor_name("K_cache_0"));
    assert(is_kv_cache_tensor_name("V_cache_0"));
    assert(is_kv_cache_tensor_name("K_cache_3"));
    assert(is_kv_cache_tensor_name("V_cache_12"));

    assert(!is_kv_cache_tensor_name(""));
    assert(!is_kv_cache_tensor_name("K_cache_"));
    assert(!is_kv_cache_tensor_name("V_cache_"));
    assert(!is_kv_cache_tensor_name("K_cache_out"));
    assert(!is_kv_cache_tensor_name("V_cache_out"));
    assert(!is_kv_cache_tensor_name("K_cache_out_0"));
    assert(!is_kv_cache_tensor_name("V_cache_out_3"));
    assert(!is_kv_cache_tensor_name("K_cache_0a"));
    assert(!is_kv_cache_tensor_name("K_cache_-1"));
    assert(!is_kv_cache_tensor_name("mask"));
    assert(!is_kv_cache_tensor_name("indices"));
    assert(!is_kv_cache_tensor_name("input"));
}

static void test_bf16_to_fp32_all_patterns()
{
    // Verify bit-exact conversion across all 65,536 16-bit BF16 patterns.
    std::vector<unsigned short> all_bf16(65536);
    for (int i = 0; i < 65536; ++i)
        all_bf16[(size_t)i] = static_cast<unsigned short>(i);

    std::vector<float> ref(65536), fast(65536);
    LLMPostprocess::convert_bf16_to_fp32_scalar(all_bf16.data(), ref.data(), 65536);
    LLMPostprocess::convert_bf16_to_fp32(all_bf16.data(), fast.data(), 65536);
    assert(std::memcmp(ref.data(), fast.data(), ref.size() * sizeof(float)) == 0);

    // Non-multiple-of-16 tail lengths.
    for (int len = 0; len <= 67; ++len)
    {
        std::vector<float> r((size_t)len), f((size_t)len);
        LLMPostprocess::convert_bf16_to_fp32_scalar(all_bf16.data() + 17, r.data(), len);
        LLMPostprocess::convert_bf16_to_fp32(all_bf16.data() + 17, f.data(), len);
        if (len > 0)
            assert(std::memcmp(r.data(), f.data(), (size_t)len * sizeof(float)) == 0);
    }
}

static void check_argmax(const std::vector<unsigned short> &buf, int skip_id)
{
    const int ref = LLMPostprocess::argmax_index_bf16_scalar(buf.data(), (int)buf.size(), skip_id);
    const int fast = LLMPostprocess::argmax_index_bf16_fast(buf.data(), (int)buf.size(), skip_id);
    if (ref != fast)
    {
        std::fprintf(stderr, "argmax mismatch: len=%zu skip=%d ref=%d fast=%d\n",
                     buf.size(), skip_id, ref, fast);
        assert(ref == fast);
    }
}

static void test_bf16_argmax_edge_cases()
{
    assert(LLMPostprocess::argmax_index_bf16_fast(nullptr, 10, -1) == 0);
    std::vector<unsigned short> empty;
    check_argmax(empty, -1);

    // Single element, including masked pad token.
    check_argmax({0x3F80}, -1);
    check_argmax({0x3F80}, 0);

    // Signed zero tie-breaking: first index must win in both orders.
    {
        std::vector<unsigned short> z1(37, 0x8000); // -0.0f
        z1[19] = 0x0000;                            // +0.0f
        check_argmax(z1, -1);
        assert(LLMPostprocess::argmax_index_bf16_fast(z1.data(), (int)z1.size(), -1) == 0);

        std::vector<unsigned short> z2(37, 0x0000); // +0.0f
        z2[19] = 0x8000;                            // -0.0f
        check_argmax(z2, -1);
        assert(LLMPostprocess::argmax_index_bf16_fast(z2.data(), (int)z2.size(), -1) == 0);
    }

    // All-negative, subnormals, -inf, +inf, NaN at index 0 and interior.
    {
        std::vector<unsigned short> neg(41, 0xC120); // -10.0f
        neg[23] = 0xBF80;                            // -1.0f
        neg[39] = 0xBF80;                            // tie at tail
        check_argmax(neg, -1);
        check_argmax(neg, 23);
        assert(LLMPostprocess::argmax_index_bf16_fast(neg.data(), (int)neg.size(), -1) == 23);
        assert(LLMPostprocess::argmax_index_bf16_fast(neg.data(), (int)neg.size(), 23) == 39);
    }
    {
        std::vector<unsigned short> infs(35, 0xFF80); // -inf
        check_argmax(infs, -1);
        check_argmax(infs, 0);
        infs[18] = 0x807F; // negative subnormal
        infs[33] = 0x0001; // positive subnormal
        check_argmax(infs, -1);
        infs[34] = 0x7F80; // +inf at last element
        check_argmax(infs, -1);
    }
    {
        std::vector<unsigned short> nan0(35, 0x3F80);
        nan0[0] = 0x7FC0; // qNaN at index 0
        check_argmax(nan0, -1);
        check_argmax(nan0, 0);

        std::vector<unsigned short> nan_mid(35, 0x3F80);
        nan_mid[17] = 0x7FC0; // qNaN in vector body
        nan_mid[29] = 0x4000; // 2.0f
        check_argmax(nan_mid, -1);
    }

    // Randomized sweep across short unaligned lengths and realistic vocab size.
    std::mt19937 rng(20261228u);
    std::uniform_int_distribution<uint32_t> dist(0, 0xFFFFu);
    for (int len = 1; len <= 67; ++len)
    {
        std::vector<unsigned short> buf((size_t)len);
        for (int i = 0; i < len; ++i)
            buf[(size_t)i] = static_cast<unsigned short>(dist(rng));
        check_argmax(buf, -1);
        check_argmax(buf, 0);
        check_argmax(buf, len / 2);
        check_argmax(buf, len - 1);
    }

    const int vocab = 151936;
    std::vector<unsigned short> logits((size_t)vocab);
    std::uniform_real_distribution<float> fdist(-20.0f, 20.0f);
    for (int trial = 0; trial < 4; ++trial)
    {
        for (int i = 0; i < vocab; ++i)
            logits[(size_t)i] = bfloat16(fdist(rng)).data;
        // Inject ties and extreme values near boundaries.
        logits[151935] = bfloat16(25.5f).data;
        logits[17] = bfloat16(25.5f).data;
        check_argmax(logits, -1);
        check_argmax(logits, 17);

        LLMPostprocess pp;
        pp.set_pad_token_id(17);
        std::vector<int> history;
        const int got = pp.apply_bf16(logits.data(), vocab, history);
        const int want = LLMPostprocess::argmax_index_bf16_scalar(logits.data(), vocab, 17);
        assert(got == want);
    }
}

int main()
{
    test_kv_cache_tensor_name();
    test_bf16_to_fp32_all_patterns();
    test_bf16_argmax_edge_cases();
#if defined(__aarch64__)
    std::printf("postprocess_bf16_test PASS (aarch64 NEON)\n");
#else
    std::printf("postprocess_bf16_test PASS (scalar)\n");
#endif
    return 0;
}
