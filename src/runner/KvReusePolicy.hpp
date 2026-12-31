#pragma once

#include <algorithm>

namespace axllm {

// Decide whether decode direct KV slot write (in-place K/V output binding into
// the K_cache/V_cache input buffer) is enabled.
//
// - AXCL backend: disabled by default because AXCL Host API (axcl_rt_engine.h)
//   does not expose AX_ENGINE_IO_FLAG_ALLOW_INPLACE, and AX650/AX8850 AXCL
//   V3.16+ device engines reject overlapping input/output buffers with
//   0x80060084. Users may opt in explicitly via AXLLM_DECODE_KV_DIRECT=1; if
//   the device rejects it at runtime, runtime_blocked latches to true and falls
//   back to the safe KV copy path.
// - AX650 on-chip backend: kept enabled by default (disable via
//   AXLLM_DECODE_KV_DIRECT=0) to preserve existing on-chip decode gains.
inline bool resolve_decode_kv_direct_enabled(bool is_axcl, const char *env_val, bool runtime_blocked = false)
{
    if (runtime_blocked)
        return false;
    if (is_axcl)
        return env_val != nullptr && env_val[0] == '1';
    return !(env_val != nullptr && env_val[0] == '0');
}

// Compute the reusable KV prefix length for an identical re-query (where
// new_tokens matches last_tokens_ids completely, leaving tokens_diff empty).
//
// Never exceeds valid_kv_len (actual precompute_len on device): if a previous
// prefill/decode failed or KV was cleared (valid_kv_len == 0), this returns 0
// so the caller performs a full prefill instead of reusing uninitialized KV.
inline int compute_identical_requery_keep(int new_len,
                                          int valid_kv_len,
                                          bool is_linear,
                                          int prefill_step,
                                          int max_history_cap)
{
    if (new_len <= 1 || valid_kv_len <= 0)
        return 0;

    int keep = std::min(new_len - 1, valid_kv_len);
    if (!is_linear)
    {
        const int step = std::max(1, prefill_step);
        if (max_history_cap > 0 && keep > max_history_cap)
            keep = max_history_cap;
        keep = (keep / step) * step;
    }
    return std::max(0, keep);
}

// Returns true when token-diff believes a non-empty prefix matches, yet device
// KV actually holds zero valid tokens (e.g. after a failed or cleared run).
inline bool should_reset_empty_kv_prefix(int token_offset, int valid_kv_len)
{
    return token_offset > 0 && valid_kv_len <= 0;
}

} // namespace axllm
