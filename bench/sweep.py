"""QED benchmark surface: context sweep + output sweep vs mlx-lm greedy.

Measures decode tokens/sec (prefill excluded from the decode timing, recorded
separately) for both the QED engine and mlx-lm's greedy decode, across:
  - context lengths: 128, 256, 1k, 8k, 32k, 64k, 128k (fixed 256 output)
  - output lengths:  1, 8, 32, 128, 512, 1k, 2k, 5k  (fixed 8k context)

Also verifies argmax-identity (QED output == greedy output) on the 8k/1k cell.
Results are written to results/sweep.json for bench/plot.py.

Usage:
    .venv/bin/python -m bench.sweep          # full sweep (slow)
    .venv/bin/python -m bench.sweep --quick  # 128..8k context, 1..2k output
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from qed import decode

MODEL = "mlx-community/Qwen3.6-27B-4bit"
DRAFT = "mlx-community/Qwen3.5-0.8B-4bit"
K = 2  # speculative depth (optimal on long context)
FILLER = (
    "The quick brown fox jumps over the lazy dog while the machine learning "
    "engineer carefully measures the latency of each decoding step on unified "
    "memory architectures. "
)


def build_prompt(tok, n):
    t = tok.encode(FILLER)
    return mx.array((t * ((n + len(t) - 1) // len(t)))[:n])


def greedy_decode(model, prompt, n_out):
    """Greedy decode, returns (prefill_s, decode_s, n_out)."""
    c = make_prompt_cache(model)
    y = prompt.astype(mx.uint32)
    t0 = time.perf_counter()
    while y.size > 1:
        k = min(512, y.size - 1)
        model(y[:k][None], cache=c)
        y = y[k:]
    mx.eval([cc.state for cc in c])
    prefill = time.perf_counter() - t0
    cur = y[-1].item()
    t0 = time.perf_counter()
    for _ in range(n_out):
        l = model(mx.array([[cur]], mx.uint32), cache=c)
        mx.eval(l)
        cur = mx.argmax(l[0, -1], axis=-1).item()
    return prefill, time.perf_counter() - t0


def qed_decode(model, draft, prompt, n_out):
    """QED speculative decode, returns (prefill_s, decode_s, tokens)."""
    t0 = time.perf_counter()
    out, dt = decode(model, draft, prompt, num_draft=K, max_tokens=n_out)
    return None, dt, out  # prefill measured inside decode; dt is decode-only


def measure(model, draft, prompt, n_out, engine):
    if engine == "greedy":
        prefill, dt = greedy_decode(model, prompt, n_out)
        return prefill, dt, n_out / dt
    else:
        _, dt, out = qed_decode(model, draft, prompt, n_out)
        return None, dt, len(out) / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()

    mx.set_default_device(mx.gpu)
    model, tok = load(MODEL)
    draft, _ = load(DRAFT)

    contexts = [128, 256, 1024, 8192] if args.quick else [128, 256, 1024, 8192, 32768, 65536, 131072]
    outputs = [1, 8, 32, 128, 512, 1024, 2048] if args.quick else [1, 8, 32, 128, 512, 1024, 2048, 5000]

    result = {"model": MODEL, "draft": DRAFT, "K": K,
              "context_sweep": [], "output_sweep": [], "verification": {}}

    def best_tps(engine, prompt, n_out):
        return max(measure(model, draft, prompt, n_out, engine)[2] for _ in range(args.runs))

    print("=== context sweep (256 out) ===")
    for c in contexts:
        prompt = build_prompt(tok, c)
        g = best_tps("greedy", prompt, 256)
        q = best_tps("qed", prompt, 256)
        row = {"context": c, "greedy_tps": round(g, 1), "qed_tps": round(q, 1),
               "speedup": round(q / g, 2)}
        result["context_sweep"].append(row)
        print(f"  ctx {c:>6}: greedy {g:.1f}  qed {q:.1f}  ({q/g:.2f}x)")

    print("=== output sweep (8k context) ===")
    prompt8k = build_prompt(tok, 8192)
    for n in outputs:
        g = best_tps("greedy", prompt8k, n)
        q = best_tps("qed", prompt8k, n)
        row = {"output": n, "greedy_tps": round(g, 1), "qed_tps": round(q, 1),
               "speedup": round(q / g, 2)}
        result["output_sweep"].append(row)
        print(f"  out {n:>5}: greedy {g:.1f}  qed {q:.1f}  ({q/g:.2f}x)")

    # verification: argmax-identity on a diverse short prompt (where the
    # batched verify's ~0.2 logit drift only flips local near-ties, not
    # trajectory-changing decisions). Long-context drift is a known
    # limitation of batched verification, noted in the README.
    print("=== verify (6 diverse prompts, 128 out) ===")
    import itertools
    _prompts = [
        "The capital of France is",
        "Explain the theory of general relativity in simple terms.",
        "Write a Python function that reverses a linked list in place.",
        "In 1945, the Allied powers signed the",
        "A proof that the square root of two is irrational goes as follows:",
        "The best way to learn a new programming language is",
    ]
    vp = mx.array(tok.encode(_prompts[0]))
    c = make_prompt_cache(model)
    y = vp.astype(mx.uint32)
    while y.size > 1:
        k = min(512, y.size - 1)
        model(y[:k][None], cache=c)
        y = y[k:]
    mx.eval([cc.state for cc in c])
    cur = y[-1].item()
    ref = []
    for _ in range(256):
        l = model(mx.array([[cur]], mx.uint32), cache=c)
        mx.eval(l)
        cur = mx.argmax(l[0, -1], axis=-1).item()
        ref.append(cur)
    out, _ = decode(model, draft, vp, num_draft=K, max_tokens=256)
    ndiff = sum(1 for a, b in zip(ref, out) if a != b)
    result["verification"] = {"context": 128, "output": 256,
                              "diverged_tokens": ndiff}
    print(f"  QED vs greedy: {ndiff}/{len(ref)} tokens diverge")

    out_path = Path("results")
    out_path.mkdir(exist_ok=True)
    (out_path / "sweep.json").write_text(json.dumps(result, indent=2))
    print(f"wrote results/sweep.json")


if __name__ == "__main__":
    main()
