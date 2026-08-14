"""Native MTP-head speculative decoding for Qwen3.6-27B (mlx-community MTP).

Replaces the separate 0.8B draft model with the model's own trained MTP head:
a ~500MB sidecar that drafts tokens from the trunk's hidden states. Higher
acceptance (MTPLX reports ~98/86/78% vs the 0.8B draft's ~68%) and no second
model in memory.

The MTP head (from the MTPLX qwen3_5_mtp reference):
    e = pre_fc_norm_embedding(embed_tokens(next_tok))
    h = pre_fc_norm_hidden(trunk_pre_norm_hidden)
    mixed = fc(concat([e, h], -1))          # 2H -> H
    out   = layers[0](mixed)                # one full-attention decoder layer
    logits = trunk_lm_head(norm(out))       # shared head

Reuses spec_mlx's per-token state kernel + rollback for the verify.
"""
import glob
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache, make_prompt_cache, trim_prompt_cache
from mlx_lm.models.qwen3_5 import DecoderLayer

from qed import engine as spec_mlx

MTP_MODEL = "mlx-community/Qwen3.6-27B-MTP-4bit"


def _make_mtp_module(args):
    class MTPHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre_fc_norm_embedding = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.pre_fc_norm_hidden = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.fc = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
            self.layers = [DecoderLayer(args=args, layer_idx=args.full_attention_interval - 1)]
            self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    return MTPHead()


def _find_safetensors(model_id):
    base = Path.home() / ".cache/huggingface/hub"
    pattern = f"{base}/models--{model_id.replace('/', '--')}/snapshots/*/model.safetensors"
    files = glob.glob(str(pattern))
    if not files:
        raise FileNotFoundError(f"no safetensors for {model_id} (download it first)")
    return sorted(files)[0]


def load_mtp(model_path="mlx-community/Qwen3.6-27B-4bit", mtp_path=MTP_MODEL, sidecar=True):
    target, tok = load(model_path)
    args = target.language_model.args
    mtp = _make_mtp_module(args)
    if sidecar:
        # MTPLX LoRA-adapted head: fc bf16, projections 4-bit group-32.
        def pred(path, mod):
            if not isinstance(mod, nn.Linear):
                return False
            if path == "fc":
                return False
            return {"group_size": 32, "bits": 4}

        nn.quantize(mtp, class_predicate=pred)
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(
            "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2", "mtp/weights.safetensors"
        )
        w = {k.replace("mtp.", ""): v for k, v in mx.load(p).items()}
        mtp.load_weights(list(w.items()), strict=True)
    else:
        nn.quantize(mtp, group_size=64, bits=4, mode="affine")
        all_w = mx.load(_find_safetensors(mtp_path))
        mtp_w = {k: v for k, v in all_w.items() if not k.startswith("language_model.")}
        mtp.load_weights(list(mtp_w.items()), strict=True)
    mx.eval(mtp.parameters())
    return target, tok, mtp


def trunk_forward(target, inputs, cache):
    """Trunk forward returning (logits, pre-norm hidden)."""
    lm = target.language_model
    inner = lm.model
    real_norm = inner.norm
    inner.norm = lambda x: x
    pre_norm = inner(inputs, cache=cache)
    inner.norm = real_norm
    post_norm = real_norm(pre_norm)
    logits = lm.lm_head(post_norm)
    return logits, pre_norm




def mtp_forward(mtp, target, hidden, next_tok_ids, mtp_cache):
    e = mtp.pre_fc_norm_embedding(target.language_model.model.embed_tokens(next_tok_ids))
    h = mtp.pre_fc_norm_hidden(hidden)
    mixed = mtp.fc(mx.concatenate([e, h], axis=-1))
    mask = create_attention_mask(mixed, mtp_cache)
    h_out = mtp.layers[0](mixed, mask=mask, cache=mtp_cache)
    logits = target.language_model.lm_head(mtp.norm(h_out))
    return logits, h_out
def speculative_generate_mtp(
    target, tok, mtp, prompt, mtp_depth=3, max_tokens=256, verbose=False
):
    cache = make_prompt_cache(target)
    y = prompt.astype(mx.uint32)
    while y.size > 1:
        n = min(512, y.size - 1)
        target(y[:n][None], cache=cache)
        y = y[n:]
    mx.eval([c.state for c in cache])

    # Bootstrap: single forward over the last prompt token -> tok0 + hidden.
    spec_mlx.CAPTURE[0] = False
    logits, hidden = trunk_forward(target, y[None], cache)
    mx.eval(logits, hidden)
    tok0 = mx.argmax(logits[0, -1], axis=-1).item()
    h = hidden[:, -1:]

    out = []
    ntoks = 0
    t_start = time.time()

    while ntoks < max_tokens:
        # 1. Iterative MTP draft (mtp_depth-1 tokens after tok0).
        draft = [tok0]
        tok_cur = tok0
        h_cur = h
        mtp_cache = KVCache()
        for _ in range(mtp_depth):
            l_mtp, h_cur = mtp_forward(
                mtp, target, h_cur, mx.array([[tok_cur]], mx.uint32), mtp_cache
            )
            mx.eval(l_mtp, h_cur)
            tok_cur = mx.argmax(l_mtp[0, -1], axis=-1).item()
            draft.append(tok_cur)

        # 2. Batched verify (mtp_depth tokens) -> logits + per-position hidden.
        spec_mlx.CAPTURE[0] = True
        v_logits, v_hidden = trunk_forward(target, mx.array([draft], mx.uint32), cache)
        spec_mlx.CAPTURE[0] = False
        v_toks = mx.argmax(v_logits[0], axis=-1)
        mx.eval(v_toks, v_hidden)
        v_list = v_toks.tolist()

        # 3. Accept: tok0 always; d1.. vs v0..
        n = 0
        while n < mtp_depth and draft[n + 1] == v_list[n]:
            n += 1
        out.append(tok0)
        out.extend(draft[1 : 1 + n])
        ntoks += n + 1
        if ntoks >= max_tokens:
            out = out[:max_tokens]
            break

        # 4. Next cycle's token + hidden come from the verify.
        tok0 = v_list[n]
        h = v_hidden[:, n : n + 1]

        # 5. Roll back the trunk by (mtp_depth - n - 1) tokens.
        trim_prompt_cache(cache, mtp_depth - n)

        if verbose:
            print(f"  cycle: accepted {n}/{mtp_depth}, total {ntoks}")

    return out, time.time() - t_start


def load_mtp_inline(base_repo, model):
    """Extract the native MTP head from a base HF model that ships it inline.

    Qwen3.8-27B stores the head under ``mtp.*`` keys in the bf16 checkpoint with
    norms shifted by -1 (mlx-lm's `sanitize` convention), so we add +1 back.
    """
    import json

    from huggingface_hub import snapshot_download

    snap = snapshot_download(base_repo)
    idx = json.load(open(f"{snap}/model.safetensors.index.json"))
    shards = {}
    for k, shard in idx["weight_map"].items():
        if k.startswith("mtp."):
            shards.setdefault(shard, []).append(k)
    if not shards:
        raise RuntimeError(f"{base_repo} has no inline MTP head")
    all_w = {}
    for shard, keys in shards.items():
        w = mx.load(f"{snap}/{shard}")
        for k in keys:
            all_w[k] = w[k]
    w = {k.replace("mtp.", ""): v for k, v in all_w.items()}
    for k in list(w):
        if "norm" in k and w[k].ndim == 1:
            w[k] = w[k] + 1.0
    args = model.language_model.args
    mtp = _make_mtp_module(args)
    mtp.load_weights(list(w.items()), strict=True)
    mx.eval(mtp.parameters())
    return mtp
