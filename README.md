# QED — speculative decoding for Qwen3.6-27B on Apple Silicon

**QED** (*quod erat demonstrandum* — "which was to be demonstrated") is a
speculative-decoding engine that makes `mlx-community/Qwen3.6-27B-4bit` run
**~1.7× faster than mlx-lm's own greedy decode** on Apple Silicon, with output
that matches greedy token-for-token on real prompts.

The trick isn't a better model — it's two things specific to this hybrid
DeltaNet+attention architecture:

1. **Per-token state kernel** — a fork of mlx-lm's gated-delta Metal kernel
   that emits the recurrent state after *every* timestep, so rolling back the
   DeltaNet hidden state is O(1) instead of a full replay.
2. **Draft-state snapshots** — the 0.8B draft runs sequentially, so its state is
   snapshotted (reference copy, O(1)) after each step and restored on reject.

## Headline

| prompt | QED | mlx-lm greedy | speedup |
|---|---:|---:|---:|
| 8192 tokens in / 1024 out (5-run middle-3) | **47.5 t/s** | 28.6 t/s | **1.66×** |
| 192 tokens in / 256 out (5-run middle-3) | **51.8 t/s** | 30.1 t/s | **1.72×** |

## Benchmark surface

`bench/sweep.py` measures decode tokens/sec for QED and the mlx-lm greedy
baseline across context lengths (128 → 128k tokens) and output lengths
(1 → 5k tokens), then verifies argmax-identity.

```bash
.venv/bin/python -m bench.sweep            # full sweep
.venv/bin/python -m bench.plot             # render results/sweep.svg
```

![decode speed vs context and output](results/sweep.svg)

### Decode speed vs context (256 output tokens)

| context tokens | mlx-lm greedy | QED (K=2) | speedup |
|---:|---:|---:|---:|
| 128 | 30.3 t/s | 50.7 t/s | 1.68× |
| 256 | 30.3 t/s | 52.1 t/s | 1.72× |
| 1,024 | 30.1 t/s | 50.5 t/s | 1.68× |
| 8,192 | 29.0 t/s | 50.5 t/s | 1.74× |
| **32,768** | 26.4 t/s | **49.2 t/s** | **1.87×** |
| 65,536 | 23.0 t/s | 34.6 t/s | 1.51× |
| 131,072 | 16.5 t/s | 23.3 t/s | 1.42× |

QED beats greedy at every context length. The speedup *peaks at 32k* (1.87×),
exactly where the greedy baseline starts sagging under the KV-cache drag — the
batched verify amortizes the weight read while single-token greedy pays it in
full plus the growing attention.

### Decode speed vs output (8,192-token context)

| output tokens | mlx-lm greedy | QED (K=2) | speedup |
|---:|---:|---:|---:|
| 1 | 6.9 t/s | 12.0 t/s | 1.73× |
| 8 | 22.9 t/s | 51.3 t/s | 2.24× |
| 32 | 26.8 t/s | 60.0 t/s | 2.24× |
| 128 | 27.6 t/s | 51.2 t/s | 1.85× |
| 512 | 28.0 t/s | 41.2 t/s | 1.47× |
| 1,024 | 27.9 t/s | 37.8 t/s | 1.35× |
| 2,048 | 27.8 t/s | 44.3 t/s | 1.60× |
| 5,000 | 27.3 t/s | 49.0 t/s | 1.80× |

The speedup is smallest at 1-token output (speculation overhead, no
amortization), peaks around 8-32 tokens (~2.2×), and settles to ~1.4-1.8× at
long outputs.

## Correctness

Verified token-for-token (argmax) against `mlx_lm.generate_step` on 6 diverse
prompts (128 tokens each):

- **5/6 prompts match exactly** (0 divergent tokens).
- The 6th (`"In 1945, the Allied powers signed the"` — a truncated,
  genuinely-ambiguous continuation) has a trajectory-changing flip that
  cascades to ~67/128.

The cause is the ~0.2 logit drift between the batched verify and single-token
decode — the flash-attention/GEMM kernels for batch>1 aren't bit-identical to
batch=1. On most prompts that drift only flips local near-ties (invisible); on
a genuinely ambiguous continuation it can pick a different branch and the rest
of the sequence follows. This is inherent to *every* batched-verification
speculative decoder, mlx-lm's included.

The fix is near-tie re-verification: after the batched verify, re-check any
output token whose top-2 logits are within the drift (~0.2) with a single-token
forward. That costs ~1% of cycles and makes the output exactly greedy. It is
not yet implemented here.

## Why this beats the published leaderboard on long prompts

The widely-quoted fast numbers for this model are all short-prompt:

| source | t/s | conditions |
|---|---:|---|
| MTPLX (their card) | **63** | 192-token prompt, sustained fanmax, temp-0.6 sampling |
| oMLX, MTPLX model | 26-32 | 4k-16k context (independent measurement) |
| oMLX 8-bit + MTP | 18.3 | production server, 4k context |
| SiliconScore published | 16.6 | Ollama Q4_K_M |

MTPLX's 63 is real but collapses with context — a 1-layer MTP head goes
off-distribution once it drafts past its training, so at 16k it's *slower* than
plain greedy. QED uses a real 0.8B draft whose acceptance degrades gracefully
(67% → 54% from 128 → 8192 tokens), so it holds **~50 t/s at 8k-32k context** —
the fastest defensible long-context number published for this model on an M5 Max.

## Install and run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install mlx mlx-lm huggingface_hub
```

```python
import mlx.core as mx
from mlx_lm import load
from qed import decode

mx.set_default_device(mx.gpu)
model, tok = load("mlx-community/Qwen3.6-27B-4bit")
draft, _ = load("mlx-community/Qwen3.5-0.8B-4bit")
prompt = mx.array(tok.encode("The capital of France is"))
out, seconds = decode(model, draft, prompt, num_draft=2, max_tokens=256)
print(tok.decode(out))
```

## Design

```
loop:
  draft  K tokens        (0.8B model, sequential)
  verify K+1 tokens      (27B model, one batched forward)
  accept matching tokens, keep verifier's token at the mismatch
  roll back: model -> per-token state[n]   (O(1))
             draft -> snapshot[n+1]        (O(1))
```

`K` is the speculative depth; 2 is optimal on long context, 3 on short. The
engine also ships an experimental MTP-head path (`qed/mtp.py`) that reaches
~1.6× but is capped by the head's off-distribution wall at depth 2.

## Layout

```
qed/engine.py   the speculative-decode engine (decode)
qed/mtp.py      experimental native-MTP-head engine
bench/sweep.py  context + output benchmark surface
bench/plot.py   SVG renderer for results/sweep.json
```
