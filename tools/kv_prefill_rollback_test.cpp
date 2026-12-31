// Host unit test (no NPU/engine) for KV reuse rollback after prefill/decode
// failure and AXCL vs AX650 decode_kv_direct policy.
#include <cstdio>
#include "runner/KvReusePolicy.hpp"

static int failures = 0;
#define CHECK(cond, msg)                                                           \
    do                                                                             \
    {                                                                              \
        if (!(cond))                                                               \
        {                                                                          \
            std::printf("FAIL: %s\n", (msg));                                      \
            ++failures;                                                            \
        }                                                                          \
        else                                                                       \
        {                                                                          \
            std::printf("ok  : %s\n", (msg));                                      \
        }                                                                          \
    } while (0)

int main()
{
    using axllm::compute_identical_requery_keep;
    using axllm::resolve_decode_kv_direct_enabled;
    using axllm::should_reset_empty_kv_prefix;

    // ---------- identical re-query KV reuse safety ----------
    // Previous run failed mid-prefill -> prev_kv=0, new_len=1271, step=256.
    // Must return 0 (full recompute), never 1024.
    CHECK(compute_identical_requery_keep(1271, 0, false, 256, 3840) == 0,
          "identical re-query with prev_kv=0 (C256) returns 0");
    CHECK(compute_identical_requery_keep(1271, 0, false, 128, 3968) == 0,
          "identical re-query with prev_kv=0 (C128) returns 0");
    CHECK(compute_identical_requery_keep(1271, -1, false, 128, 3968) == 0,
          "identical re-query with negative prev_kv returns 0");
    CHECK(compute_identical_requery_keep(1271, 0, true, 128, 3968) == 0,
          "linear model identical re-query with prev_kv=0 returns 0");

    // Partial valid KV (< new_len) must clamp to valid_kv_len and chunk-align down.
    CHECK(compute_identical_requery_keep(1271, 200, false, 256, 3840) == 0,
          "partial prev_kv < 1 chunk aligns down to 0");
    CHECK(compute_identical_requery_keep(1271, 600, false, 256, 3840) == 512,
          "partial prev_kv=600 (C256) clamps and aligns to 512");
    CHECK(compute_identical_requery_keep(1271, 600, true, 256, 3840) == 600,
          "linear model partial prev_kv=600 clamps to 600");

    // Healthy identical re-query (prev_kv >= new_len): preserves normal fast reuse.
    CHECK(compute_identical_requery_keep(1271, 1377, false, 128, 3968) == 1152,
          "healthy C128 identical re-query reuses 1152 tokens");
    CHECK(compute_identical_requery_keep(1271, 1377, false, 256, 3840) == 1024,
          "healthy C256 identical re-query reuses 1024 tokens");
    CHECK(compute_identical_requery_keep(5000, 5200, false, 128, 3968) == 3968,
          "healthy identical re-query caps at max_history_cap=3968");
    CHECK(compute_identical_requery_keep(1, 10, false, 128, 3968) == 0,
          "single-token prompt re-query returns 0");

    // Empty KV guard when token_diff matched a stale token prefix.
    CHECK(should_reset_empty_kv_prefix(1271, 0),
          "offset=1271 with valid_kv=0 triggers full reset");
    CHECK(!should_reset_empty_kv_prefix(0, 0),
          "offset=0 with valid_kv=0 does not spuriously reset");
    CHECK(!should_reset_empty_kv_prefix(1024, 1024),
          "offset=1024 with valid_kv=1024 allowed");

    // ---------- decode_kv_direct policy ----------
    // AXCL backend: default OFF; explicit '1' opts in unless runtime_blocked.
    CHECK(!resolve_decode_kv_direct_enabled(true, nullptr, false),
          "AXCL default (unset env) disables decode_kv_direct");
    CHECK(!resolve_decode_kv_direct_enabled(true, "0", false),
          "AXCL env=0 disables decode_kv_direct");
    CHECK(resolve_decode_kv_direct_enabled(true, "1", false),
          "AXCL env=1 explicitly enables decode_kv_direct");
    CHECK(!resolve_decode_kv_direct_enabled(true, "1", true),
          "AXCL runtime_blocked overrides explicit env=1");

    // AX650 on-chip backend: default ON; explicit '0' disables; runtime_blocked overrides.
    CHECK(resolve_decode_kv_direct_enabled(false, nullptr, false),
          "AX650 on-chip default (unset env) keeps decode_kv_direct enabled");
    CHECK(resolve_decode_kv_direct_enabled(false, "1", false),
          "AX650 on-chip env=1 keeps decode_kv_direct enabled");
    CHECK(!resolve_decode_kv_direct_enabled(false, "0", false),
          "AX650 on-chip env=0 disables decode_kv_direct");
    CHECK(!resolve_decode_kv_direct_enabled(false, nullptr, true),
          "AX650 on-chip runtime_blocked falls back safely");

    if (failures == 0)
    {
        std::printf("\nkv_prefill_rollback_test: ALL PASS\n");
        return 0;
    }
    std::printf("\nkv_prefill_rollback_test: %d FAILURE(S)\n", failures);
    return 1;
}
