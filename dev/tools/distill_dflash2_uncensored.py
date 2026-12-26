# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["mlx>=0.31", "numpy", "safetensors>=0.6", "ml-dtypes"]
# ///
"""Distill Nano's on-policy continuations into a local Code draft.

Source: https://huggingface.co/sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code

Run Splash with the uncensored Nano target, the Code draft and
SPLASH_V4_DFLASH_TAPS=/path/train.df2span. Use one file per process.
Then run:
  uv run dev/tools/distill_dflash2_uncensored.py --spans train.df2span \
      --out-dir ~/models/drafts/nano-local --rank 32 --steps 1000
  uv run dev/tools/distill_dflash2_uncensored.py --dry-run  # synthetic, CPU only

DF2SPAN1: repeated little-endian records, magic followed by four uint32s
(lane, absolute first position, rows, flags: decode=1, reset=2). Each row is
one uint32 committed token and five consecutive BF16[3072] block readouts.
Prefill rows provide context only. No rejected branches or future taps enter
an anchor's context. The target supplies the frozen embedding and output head;
neither is part of the 81-tensor draft. See runtime/model/DFlashDraft.cpp and
runtime/metal/kernels/decode/{draft,sampling}.metal for the inference equations.
"""

import argparse
import json
import math
import struct
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import ml_dtypes  # Registers NumPy BF16 for safetensors' MLX reader.
import mlx.core as mx
import numpy as np
from safetensors import safe_open

HEADER = struct.Struct("<8sIIII")
TAPS = [0, 10, 19, 29, 39]
WINDOW, BLOCK, K = 2048, 16, 16
SELECTOR = "candidate_selector."
NANO = dict(
    hidden_size=3072,
    intermediate_size=12288,
    num_attention_heads=24,
    num_key_value_heads=8,
    head_dim=128,
    num_hidden_layers=5,
    vocab_size=262144,
    num_target_layers=40,
    model_type="qwen3",
    dtype="bfloat16",
    no_rope_layers=[4],
    is_causal=False,
    hidden_act="silu",
    rms_norm_eps=1e-6,
    rope_theta=10000,
    attention_bias=False,
    tie_word_embeddings=False,
)
DRAFT = dict(
    block_size=BLOCK,
    conv_kernel_size=4,
    conv_group_size=16,
    selector_rank=256,
    target_layer_ids=TAPS,
    tap_mode="block_readout",
    mask_token_id=999,
)


def configuration(directory):
    cfg = json.loads((directory / "config.json").read_text())
    draft = cfg["dflash_config"]
    for actual, expected in ((cfg, NANO), (draft, DRAFT)):
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"expected {key}={value}, got {actual.get(key)}")
    if cfg["architectures"] != ["DFlash2DraftModel"] or cfg["rope_parameters"] != {
        "rope_type": "default",
        "rope_theta": NANO["rope_theta"],
    }:
        raise ValueError("expected a Nano DFlash2 draft with default RoPE")
    # The published checkpoint advertises 4096/32. Splash runs 2048/16.
    if cfg["sliding_window"] not in (WINDOW, 4096) or draft["selector_top_k"] not in (
        K,
        32,
    ):
        raise ValueError("unsupported DFlash2 attention window or selector width")
    cfg["sliding_window"], draft["selector_top_k"] = WINDOW, K
    return cfg


def schema(cfg):
    h, f, v = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    d = cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * d
    draft = cfg["dflash_config"]
    rank, taps = draft["selector_rank"], draft["conv_kernel_size"]
    shapes = {
        "fc.weight": (h, h * len(TAPS)),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        SELECTOR + "hidden_projection.weight": (rank, h),
        SELECTOR + "predecessor_codebook": (v, rank),
        SELECTOR + "successor_codebook": (v, rank),
    }
    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        shapes[p + "input_layernorm.weight"] = shapes[
            p + "post_attention_layernorm.weight"
        ] = (h,)
        for name in ("attention_conv", "mlp_conv"):
            shapes[p + name + ".base_kernel"] = (2, taps, h)
            shapes[p + name + ".kernel_projection.weight"] = (
                2 * taps * (h // draft["conv_group_size"]),
                h,
            )
        for name in ("q", "k", "v", "o"):
            shapes[p + f"self_attn.{name}_proj.weight"] = (
                kv if name in ("k", "v") else h,
                h,
            )
        for name in ("q", "k"):
            shapes[p + f"self_attn.{name}_norm.weight"] = (d,)
        for name in ("gate", "up", "down"):
            shapes[p + f"mlp.{name}_proj.weight"] = (h, f) if name == "down" else (f, h)
    return shapes


def check_weights(weights, cfg):
    expected = schema(cfg)
    if weights.keys() != expected.keys():
        raise ValueError(
            f"unexpected or missing draft tensors: {weights.keys() ^ expected.keys()}"
        )
    for name, shape in expected.items():
        if weights[name].shape != shape or weights[name].dtype != mx.bfloat16:
            raise ValueError(f"expected BF16 {shape} for {name}")


def target_weights(directory, cfg):
    # Fetch two tensors only; never load all the experts in their shards.
    index = json.loads((directory / "consolidated.safetensors.index.json").read_text())[
        "weight_map"
    ]
    result = []
    for name in ("tok_embeddings.weight", "output.weight"):
        with safe_open(directory / index[name], framework="mlx") as f:
            w = f.get_tensor(name)
        if w.shape != (cfg["vocab_size"], cfg["hidden_size"]) or w.dtype != mx.bfloat16:
            raise ValueError(f"unexpected Nano target tensor {name}")
        result.append(w)
    return result


def row_dtype(cfg):
    return np.dtype(
        [("token", "<u4"), ("taps", "<u2", (len(TAPS), cfg["hidden_size"]))]
    )


def examples(path, cfg):
    dtype = row_dtype(cfg)
    lanes = {}

    def example(history, pending, end):
        anchor = end - len(pending)
        context = np.stack(history).reshape(len(history), -1)
        tokens = np.array([r["token"] for r in pending], dtype=np.int32)
        return mx.array(context).view(mx.bfloat16), mx.array(tokens), anchor

    with path.open("rb") as stream:
        while raw := stream.read(HEADER.size):
            if len(raw) != HEADER.size:
                raise ValueError(f"{path}: truncated DF2SPAN1 header")
            magic, lane, start, count, flags = HEADER.unpack(raw)
            if (
                magic != b"DF2SPAN1"
                or lane >= 8
                or not 0 < count <= WINDOW
                or flags & ~3
            ):
                raise ValueError(f"{path}: invalid DF2SPAN1 header")
            rows = np.fromfile(stream, dtype=dtype, count=count)
            if len(rows) != count or np.any(rows["token"] >= cfg["vocab_size"]):
                raise ValueError(f"{path}: truncated rows or out-of-range token")
            history, pending, end = lanes.get(lane, (None, [], -1))
            if flags & 2 or start != end or (pending and not flags & 1):
                if len(pending) >= 2:
                    yield example(history, pending, end)
                history, pending = deque(maxlen=WINDOW - 1), []
            for pos, row in enumerate(rows, start):
                if not flags & 1 or not history:
                    history.append(row["taps"])
                    continue
                pending.append(row)
                if len(pending) == BLOCK:
                    yield example(history, pending, pos + 1)
                    history.extend(r["taps"] for r in pending[:-1])
                    pending = pending[-1:]  # Last label becomes the next anchor.
            lanes[lane] = history, pending, start + count
    for history, pending, end in lanes.values():
        if len(pending) >= 2:
            yield example(history, pending, end)


def batches(paths, cfg):
    while True:
        found = False
        for path in paths:
            for sample in examples(path, cfg):
                found = True
                yield sample
        if not found:
            raise ValueError(
                "no consecutive decode tokens with preceding context in the supplied spans"
            )


def chunked_ce(hidden, head, labels, chunk=16384):
    """Exact vocabulary normalization and global top K without a full-vocabulary sort."""
    log_z, gold, top, ids = None, 0, None, None
    for start in range(0, head.shape[0], chunk):
        scores = (hidden @ head[start : start + chunk].T).astype(mx.float32)
        local_z = mx.logsumexp(scores, axis=1)
        log_z = local_z if log_z is None else mx.logaddexp(log_z, local_z)
        col = labels - start
        at = mx.clip(col, 0, scores.shape[1] - 1)
        gold = gold + mx.where(
            col == at, mx.take_along_axis(scores, at[:, None], 1)[:, 0], 0
        )
        candidates = mx.broadcast_to(
            mx.arange(start, start + scores.shape[1]), scores.shape
        )
        if top is not None:
            scores = mx.concatenate([top, scores], axis=1)
            candidates = mx.concatenate([ids, candidates], axis=1)
        keep = mx.argpartition(-mx.stop_gradient(scores), K - 1, axis=1)[:, :K]
        top = mx.take_along_axis(scores, keep, 1)
        ids = mx.take_along_axis(candidates, keep, 1)
    return log_z - gold, top, ids


class Draft:
    def __init__(self, cfg, weights, target, rank):
        check_weights(weights, cfg)
        self.cfg, self.w = cfg, weights
        self.embedding, self.head = target
        # Freeze layer norms, base kernels and codebooks. Train FP32 low-rank
        # updates for every linear projection, including both dynamic kernels.
        self.adapters, self.energy = {}, {}
        for key, w in weights.items():
            if w.ndim == 2 and key.endswith(".weight"):
                m, n = w.shape
                self.adapters[key] = [
                    mx.random.normal((rank, n)) / math.sqrt(n),
                    mx.zeros((m, rank)),
                ]
                self.energy[key] = mx.sum(mx.square(w.astype(mx.float32)))
        mx.eval(self.adapters, self.energy)

    def updates(self, adapters):
        # ||BA||_F² = tr(B'B AA'). Normalize L2-SP by each pretrained
        # matrix's own scale, without materializing a dense update per step.
        # Smoothly bound relative RMS drift to 2.5%, including at export.
        updates, penalty = {}, 0
        for name, (a, b) in adapters.items():
            energy = mx.maximum(mx.sum((b.T @ b) * (a @ a.T)), 0)
            relative = energy / self.energy[name]
            scale = mx.rsqrt(1 + relative / 0.025**2)
            updates[name] = (a, b * scale)
            penalty = penalty + relative * scale**2
        return updates, penalty / len(updates)

    def loss(self, adapters, taps, tokens, anchor):
        cfg, w = self.cfg, self.w
        updates, l2sp = self.updates(adapters)
        draft = cfg["dflash_config"]
        d, group = cfg["head_dim"], draft["conv_group_size"]

        def linear(x, name):
            key = name + ".weight"
            a, b = updates[key]
            return x @ w[key].T + ((x.astype(mx.float32) @ a.T) @ b.T).astype(x.dtype)

        def norm(x, name):
            return mx.fast.rms_norm(x, w[name + ".weight"], cfg["rms_norm_eps"])

        def convolution(x, name, dynamic, stage, residual=0):
            # Both stages use the same dynamic projection of the *input* RMS norm.
            base = (
                w[name + ".base_kernel"][stage]
                .astype(mx.float32)
                .reshape(-1, cfg["hidden_size"] // group, group)
            )
            value = residual
            for t in range(draft["conv_kernel_size"]):
                shifted = x if t == 0 else mx.pad(x[:-t], [(t, 0), (0, 0)])
                kernel = base[t] + dynamic[:, stage, t, :, None]
                value = value + shifted * kernel.reshape(BLOCK, -1)
            return value.astype(x.dtype)

        context = norm(linear(taps, "fc"), "hidden_norm")
        c = context.shape[0]
        # The entire current block is visible. Only the past K/V ring slides,
        # including on the final NoPE layer, as in Splash's draft attention.
        mask = mx.arange(c + BLOCK)[None, :] > mx.arange(c, c + BLOCK)[:, None] - WINDOW
        x = self.embedding[
            mx.concatenate([tokens[:1], mx.full((BLOCK - 1,), draft["mask_token_id"])])
        ]
        for i in range(cfg["num_hidden_layers"]):
            p = f"layers.{i}."
            attn = p + "self_attn."
            conv = p + "attention_conv"
            y = norm(x, p + "input_layernorm")
            dyn = linear(y, conv + ".kernel_projection").reshape(
                BLOCK, 2, draft["conv_kernel_size"], -1
            )
            y = convolution(y, conv, dyn, 0)
            kv = mx.concatenate([context, y])

            def project(rows, which, heads):
                z = (
                    linear(rows, attn + which + "_proj")
                    .reshape(1, -1, heads, d)
                    .transpose(0, 2, 1, 3)
                )
                if which == "v":
                    return z
                z = norm(z, attn + which + "_norm")
                if i not in cfg["no_rope_layers"]:
                    z = mx.fast.rope(
                        z,
                        d,
                        traditional=False,
                        base=cfg["rope_theta"],
                        scale=1.0,
                        offset=anchor if which == "q" else anchor - c,
                    )
                return z

            q = project(y, "q", cfg["num_attention_heads"])
            key = project(kv, "k", cfg["num_key_value_heads"])
            value = project(kv, "v", cfg["num_key_value_heads"])
            y = mx.fast.scaled_dot_product_attention(
                q, key, value, scale=d**-0.5, mask=mask
            )
            y = linear(y.transpose(0, 2, 1, 3).reshape(BLOCK, -1), attn + "o_proj")
            x = convolution(y, conv, dyn, 1, x)
            conv = p + "mlp_conv"
            y = norm(x, p + "post_attention_layernorm")
            dyn = linear(y, conv + ".kernel_projection").reshape(
                BLOCK, 2, draft["conv_kernel_size"], -1
            )
            y = convolution(y, conv, dyn, 0)
            gate = linear(y, p + "mlp.gate_proj")
            y = linear(
                gate * mx.sigmoid(gate) * linear(y, p + "mlp.up_proj"),
                p + "mlp.down_proj",
            )
            x = convolution(y, conv, dyn, 1, x)

        hidden = norm(x[1 : tokens.size], "norm")
        labels = tokens[1:]
        ce, unary, ids = chunked_ce(hidden, self.head, labels)
        # Teacher-force the true predecessor. A missing gold candidate gets
        # vocabulary CE alone, never a fabricated transition outside the top 16.
        pred = w[SELECTOR + "predecessor_codebook"][tokens[:-1]]
        succ = w[SELECTOR + "successor_codebook"][ids]
        pair = pred.astype(mx.float32) * linear(
            hidden, SELECTOR + "hidden_projection"
        ).astype(mx.float32)
        scores = unary + mx.sum(pair[:, None, :] * succ, axis=2)
        hit = ids == labels[:, None]
        selector = mx.logsumexp(scores, axis=1) - mx.sum(
            mx.where(hit, scores, 0), axis=1
        )
        weight = mx.exp(-mx.arange(labels.size, dtype=mx.float32) / 7)
        selected = weight * mx.any(hit, axis=1)
        return (
            mx.sum(weight * ce) / mx.sum(weight)
            + mx.sum(selected * selector) / mx.maximum(mx.sum(selected), 1e-8)
            + l2sp
        )

    def fit(self, data, steps, learning_rate):
        from mlx.optimizers import AdamW

        optimizer = AdamW(learning_rate=learning_rate, bias_correction=True)
        loss_grad = mx.value_and_grad(self.loss)
        for step in range(1, steps + 1):
            loss, grads = loss_grad(self.adapters, *next(data))
            self.adapters = optimizer.apply_gradients(grads, self.adapters)
            mx.eval(loss, self.adapters, optimizer.state)
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"nonfinite loss at step {step}")
            if step == 1 or step % 10 == 0 or step == steps:
                print(f"step {step}/{steps}: loss {loss.item():.6f}", flush=True)

    def save(self, directory):
        merged = dict(self.w)
        updates, drift = self.updates(self.adapters)
        if not math.isfinite(drift.item()):
            raise FloatingPointError("nonfinite LoRA update")
        for key, (a, b) in updates.items():
            merged[key] = (self.w[key].astype(mx.float32) + b @ a).astype(mx.bfloat16)
            mx.eval(merged[key])
        check_weights(merged, self.cfg)
        directory.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(
            directory / "model.safetensors", merged, metadata={"format": "pt"}
        )
        (directory / "config.json").write_text(json.dumps(self.cfg, indent=2) + "\n")


def dry_run():
    mx.set_default_device(mx.cpu)
    mx.random.seed(1)
    cfg = dict(
        NANO,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        sliding_window=WINDOW,
        dflash_config=dict(DRAFT, selector_rank=8, selector_top_k=K, mask_token_id=63),
    )

    def random(shape):
        return (0.1 * mx.random.normal(shape)).astype(mx.bfloat16)

    weights = {
        name: mx.ones(shape, dtype=mx.bfloat16) if len(shape) == 1 else random(shape)
        for name, shape in schema(cfg).items()
    }
    model = Draft(cfg, weights, (random((64, 32)), random((64, 32))), rank=32)
    hidden, labels = random((3, 32)), mx.array([0, 31, 63])
    ce, top, ids = chunked_ce(hidden, model.head, labels, chunk=21)
    full = (hidden @ model.head.T).astype(mx.float32)
    assert mx.allclose(
        ce, mx.logsumexp(full, 1) - full[mx.arange(3), labels], atol=1e-5
    ).item()
    assert mx.array_equal(mx.sort(top), mx.sort(full)[:, -K:]).item()
    assert mx.array_equal(top, mx.take_along_axis(full, ids, 1)).item()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "train.df2span"
        rows = np.zeros(24, dtype=row_dtype(cfg))
        rows["token"] = np.arange(24)
        rows["taps"] = (
            np.arange(1, 25)[:, None, None].astype(ml_dtypes.bfloat16).view(np.uint16)
        )
        with path.open("wb") as stream:
            for lane, start, end, flags in [
                (0, 0, 4, 2),
                (0, 4, 10, 1),
                (1, 0, 4, 2),
                (0, 10, 24, 1),
            ]:
                stream.write(HEADER.pack(b"DF2SPAN1", lane, start, end - start, flags))
                rows[start:end].tofile(stream)
        samples = list(examples(path, cfg))
        assert [
            (anchor, taps.shape[0], tokens.size) for taps, tokens, anchor in samples
        ] == [(4, 4, 16), (19, 19, 5)]
        assert samples[0][0][-1, 0].item() == 4 and samples[1][1][0].item() == 19
        model.fit(iter(samples), 2, 1e-3)
        model.save(Path(tmp))
        merged = mx.load(Path(tmp) / "model.safetensors")
        check_weights(merged, cfg)
        assert len(merged) == 81
        for key in (
            "fc.weight",
            "layers.0.mlp_conv.kernel_projection.weight",
            SELECTOR + "hidden_projection.weight",
        ):
            before = weights[key].astype(mx.float32)
            delta = merged[key].astype(mx.float32) - before
            drift = mx.sqrt(mx.sum(delta**2) / mx.sum(before**2)).item()
            assert 0 < drift < 0.03, (key, drift)
        assert mx.array_equal(merged["norm.weight"], weights["norm.weight"]).item()
        print(
            "CPU dry run passed: spans, chunked CE, five layers, LoRA training, 81 BF16 tensors reloaded"
        )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--draft-dir",
        type=Path,
        default=Path.home() / "models/drafts/nano-dflash2-code",
    )
    p.add_argument(
        "--target-dir",
        type=Path,
        default=Path.home() / "models/nemochonk-nano-uncensored",
    )
    p.add_argument("--spans", nargs="+", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise a tiny synthetic model on CPU without checkpoints",
    )
    args = p.parse_args()
    if args.dry_run:
        return dry_run()
    if not args.spans or not args.out_dir:
        p.error("training requires --spans and --out-dir")
    if args.steps < 1 or args.rank < 1 or not 0 < args.learning_rate < math.inf:
        p.error("steps, rank and learning rate must be positive")
    out = args.out_dir.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        p.error("choose a new or empty output directory")
    directory = args.draft_dir.expanduser()
    cfg = configuration(directory)
    weights = mx.load(directory / "model.safetensors")
    check_weights(weights, cfg)
    model = Draft(
        cfg, weights, target_weights(args.target_dir.expanduser(), cfg), args.rank
    )
    model.fit(
        batches([p.expanduser() for p in args.spans], cfg),
        args.steps,
        args.learning_rate,
    )
    model.save(out)
    print(f"Saved merged Nano DFlash2 draft to {out}")


if __name__ == "__main__":
    main()
