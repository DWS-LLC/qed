"""Speculative decoding for Qwen3.6-27B hybrid (DeltaNet + attention) on MLX.

Eliminates the recurrent-state rollback cost by having the gated-delta Metal
kernel emit per-token states, so a spec-decode rollback is O(1) instead of a
full replay. Only the DeltaNet layers (ArraysCache) need this; attention layers
already use trimmable KVCache.
"""
import time
import statistics
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm import load
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache
from mlx_lm.models.gated_delta import compute_g

# ----------------------------------------------------------------------------
# Per-token gated-delta kernel (scalar gating, no mask).
# Identical to mlx_lm's kernel, plus a `state_per_t` output of shape
# [B, T, Hv, Dv, Dk] holding the state after every timestep.
# ----------------------------------------------------------------------------
_KERNEL_SRC = """
auto n = thread_position_in_grid.z;
auto b_idx = n / Hv;
auto hv_idx = n % Hv;
auto hk_idx = hv_idx / (Hv / Hk);
constexpr int n_per_t = Dk / 32;
auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
y += b_idx * T * Hv * Dv + hv_idx * Dv;
auto dk_idx = thread_position_in_threadgroup.x;
auto dv_idx = thread_position_in_grid.y;
auto i_state = state_in + (n * Dv + dv_idx) * Dk;
auto o_state = state_out + (n * Dv + dv_idx) * Dk;
float state[n_per_t];
for (int i = 0; i < n_per_t; ++i) {
  auto s_idx = n_per_t * dk_idx + i;
  state[i] = static_cast<float>(i_state[s_idx]);
}
auto g_ = g + b_idx * T * Hv + hv_idx;
auto beta_ = beta + b_idx * T * Hv;
for (int t = 0; t < T; ++t) {
  if (true) {
    float kv_mem = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
      auto s_idx = n_per_t * dk_idx + i;
      state[i] = state[i] * g_[0];
      kv_mem += state[i] * k_[s_idx];
    }
    kv_mem = simd_sum(kv_mem);
    auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
    float out = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
      auto s_idx = n_per_t * dk_idx + i;
      state[i] = state[i] + k_[s_idx] * delta;
      out += state[i] * q_[s_idx];
    }
    out = simd_sum(out);
    if (thread_index_in_simdgroup == 0) {
      y[dv_idx] = static_cast<InT>(out);
    }
  } else {
    y[dv_idx] = static_cast<InT>(0);
  }
  auto p_state = state_per_t + (b_idx * T + t) * (Hv * Dv * Dk) + hv_idx * (Dv * Dk) + dv_idx * Dk;
  for (int i = 0; i < n_per_t; ++i) {
    p_state[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
  }
  q_ += Hk * Dk;
  k_ += Hk * Dk;
  v_ += Hv * Dv;
  y += Hv * Dv;
  g_ += Hv;
  beta_ += Hv;
}
for (int i = 0; i < n_per_t; ++i) {
  auto s_idx = n_per_t * dk_idx + i;
  o_state[s_idx] = static_cast<StT>(state[i]);
}
"""

_per_t_kernel = mx.fast.metal_kernel(
    name="gated_delta_step_per_t",
    input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
    output_names=["y", "state_out", "state_per_t"],
    source=_KERNEL_SRC,
)


def gated_delta_update_per_t(q, k, v, a, b, A_log, dt_bias, state):
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    beta = mx.sigmoid(b)
    g = compute_g(A_log, a, dt_bias)
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    return _per_t_kernel(
        inputs=[q, k, v, g, beta, state, T],
        template=[
            ("InT", q.dtype),
            ("StT", state.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid=(32, Dv, B * Hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape, (B, T, Hv, Dv, Dk)],
        output_dtypes=[q.dtype, state.dtype, state.dtype],
    )


# ----------------------------------------------------------------------------
# Patch ArraysCache: per-token state rollback.
# ----------------------------------------------------------------------------
def _store_history(self, conv_input, state_per_t):
    self._conv_input = conv_input
    self._state_per_t = state_per_t


def _arrays_is_trimmable(self):
    return True


def _arrays_trim(self, amount):
    if amount > 0 and getattr(self, "_state_per_t", None) is not None:
        T = self._state_per_t.shape[1]
        n = T - 1 - amount  # accepted count
        if 0 <= n < T:
            self.cache[1] = self._state_per_t[:, n]
            self.cache[0] = mx.contiguous(self._conv_input[:, n + 1 : n + 4, :])
    self._state_per_t = None
    self._conv_input = None
    return amount


ArraysCache.store_history = _store_history
ArraysCache.is_trimmable = _arrays_is_trimmable
ArraysCache.trim = _arrays_trim

# ----------------------------------------------------------------------------
# Patch GatedDeltaNet.__call__ to capture per-token states when CAPTURE is on.
# ----------------------------------------------------------------------------
CAPTURE = [False]  # module-level flag (boxed for monkeypatch visibility)

from mlx_lm.models.qwen3_5 import GatedDeltaNet
from mlx_lm.models.gated_delta import gated_delta_update as _orig_update

_orig_call = GatedDeltaNet.__call__


def _patched_call(self, inputs, mask=None, cache=None):
    if not CAPTURE[0]:
        return _orig_call(self, inputs, mask=mask, cache=cache)

    # Replicate the original body with per-token state capture.
    B, S, _ = inputs.shape
    if self.sharding_group is not None:
        inputs = sum_gradients(self.sharding_group)(inputs)
    qkv = self.in_proj_qkv(inputs)
    z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
    b = self.in_proj_b(inputs)
    a = self.in_proj_a(inputs)

    if cache is not None and cache[0] is not None:
        conv_state = cache[0]
    else:
        conv_state = mx.zeros(
            (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
        )

    if mask is not None:
        qkv = mx.where(mask[..., None], qkv, 0)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    if cache is not None:
        n_keep = self.conv_kernel_size - 1
        if cache.lengths is not None:
            ends = mx.clip(cache.lengths, 0, S)
            positions = (ends[:, None] + mx.arange(n_keep))[..., None]
            cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
        else:
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
    conv_out = nn.silu(self.conv1d(conv_input))

    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
            [self.num_k_heads, self.num_k_heads, self.num_v_heads],
            [self.head_k_dim, self.head_k_dim, self.head_v_dim],
        )
    ]

    state = cache[1] if cache else None
    inv_scale = k.shape[-1] ** -0.5
    q = (inv_scale**2) * mx.fast.rms_norm(q, None, 1e-6)
    k = inv_scale * mx.fast.rms_norm(k, None, 1e-6)

    out, state, state_per_t = gated_delta_update_per_t(
        q, k, v, a, b, self.A_log, self.dt_bias, state
    )

    if cache is not None:
        cache[1] = state
        cache.store_history(mx.contiguous(conv_input), state_per_t)
        cache.advance(S)

    out = self.norm(out, z)
    out = self.out_proj(out.reshape(B, S, -1))

    if self.sharding_group is not None:
        out = mx.distributed.all_sum(out, group=self.sharding_group)
    return out


GatedDeltaNet.__call__ = _patched_call

# ----------------------------------------------------------------------------
# Speculative loop.
# ----------------------------------------------------------------------------
def _snap_cache(cache_list):
    """Save each cache's state (references for ArraysCache, offset for KVCache)."""
    out = []
    for c in cache_list:
        if isinstance(c, ArraysCache):
            out.append(("A", list(c.cache)))
        else:
            out.append(("K", c.offset))
    return out


def _restore_cache(cache_list, snaps):
    for c, s in zip(cache_list, snaps):
        if s[0] == "A":
            c.cache = s[1]
        else:
            c.offset = s[1]


def speculative_generate(
    model, draft_model, prompt, num_draft=3, max_tokens=256, verbose=False
):
    from mlx_lm.models.cache import trim_prompt_cache

    model_cache = make_prompt_cache(model)
    draft_cache = make_prompt_cache(draft_model)
    y = prompt.astype(mx.uint32)

    # Prefill both models, leaving the final prompt token unprocessed.
    while y.size > 1:
        n = min(512, y.size - 1)
        model(y[:n][None], cache=model_cache)
        draft_model(y[:n][None], cache=draft_cache)
        mx.eval([c.state for c in model_cache], [c.state for c in draft_cache])
        y = y[n:]

    draft_y = y  # [last_prompt_token]
    out = []
    ntoks = 0
    t0 = time.time()

    while ntoks < max_tokens:
        # 1. Draft K tokens sequentially, snapshotting state after each step.
        CAPTURE[0] = False
        draft_toks = []
        draft_snaps = [_snap_cache(draft_cache)]
        yy = draft_y
        for _ in range(num_draft):
            d_logits = draft_model(yy[None], cache=draft_cache)
            yy = mx.argmax(d_logits[:, -1, :], axis=-1)
            mx.async_eval(yy)
            draft_toks.append(yy)
            draft_snaps.append(_snap_cache(draft_cache))

        # 2. Verify K+1 tokens batched, capturing per-token states.
        CAPTURE[0] = True
        v_input = mx.concatenate([y] + draft_toks)
        v_logits = model(v_input[None], cache=model_cache)
        CAPTURE[0] = False
        v_toks = mx.argmax(v_logits[0], axis=-1)
        mx.eval(v_toks, *draft_toks)
        draft_list = [d.item() for d in draft_toks]
        v_list = v_toks.tolist()

        # 3. Accept.
        n = 0
        while n < num_draft and draft_list[n] == v_list[n]:
            n += 1
        out.extend(draft_list[:n])
        out.append(v_list[n])
        ntoks += n + 1
        if ntoks >= max_tokens:
            out = out[:max_tokens]
            break

        # 4. Set up the next cycle's inputs.
        y = mx.array([v_list[n]], mx.uint32)
        if n == num_draft:
            draft_y = mx.concatenate(
                [mx.array(draft_list[-1:], mx.uint32), y]
            )
        else:
            draft_y = y

        # 5. Roll back the model cache (per-token states) and the draft cache
        #    (snapshot of sequential state).
        trim_prompt_cache(model_cache, num_draft - n)
        if n < num_draft:
            _restore_cache(draft_cache, draft_snaps[n + 1])

        if verbose:
            print(f"  cycle: accepted {n}/{num_draft}, total {ntoks}")

    return out, time.time() - t0
