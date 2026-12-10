"""Direct-Rung Quantization-Aware LoRA Fine-Tuning for Cactus Compute Needle 3.

Uses Cactus's official `rung()`, `SimpleAttentionNetwork`, `cq_ste_params`, `merge_lora`,
and `write_export` primitives to fine-tune a target N-layer subnetwork (e.g., 6L or 8L,
<=27 MiB) directly rather than training 20 layers and slicing an untrained rung head.

Features:
- Separate held-out validation JSONL (zero trajectory leakage)
- Gradient accumulation, AdamW weight decay, warmup + cosine LR decay
- Early stopping on best validation loss (restores best LoRA weights)
- Direct W4A8 `.cact` archive export + adapter `.safetensors` persistence
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from cactus.agent import fetch
from cactus.model.architecture import ConfidenceHead, SimpleAttentionNetwork, effective_kv_window
from cactus.model.checkpoints import read_adapter, write_adapter
from cactus.model.export import read_tokenizer_blob, write_export
from cactus.model.finetune import (
    _encode,
    init_lora,
    lora_target_paths,
    merge_lora,
    read_examples,
    rung,
)
from cactus.model.quantize import WEIGHT_BITS, configure_deploy, cq_ste_params
from cactus.model.run import load_checkpoint
from cactus.model.tokenizer import get_tokenizer


def select_stratified(path: str, max_per_class: int, seed: int, abstain_ratio: float = 1.0) -> list[dict]:
    buckets: dict[str, list[dict]] = {}
    for ex in read_examples(path):
        ans = ex.get("answers") or []
        q = ex.get("query", "")
        if not ans:
            if "NaN" in q or "inf" in q or "POP:-" in q or "POP:0\n" in q or "CFL:-" in q or "GOAL:" not in q:
                key = "abstain:invalid"
            elif any(g in q for g in ("CONFLICT", "NO_OP", "AMBIGUOUS", "RESOURCE_EXHAUSTED")):
                key = "abstain:conflict"
            elif any(g in q for g in ("MONITOR_ONLY", "NO_INTERVENTION", "IDLE_OBSERVE")):
                key = "abstain:safe"
            else:
                key = "abstain:stable"
        else:
            name = ans[0]["name"]
            args = ans[0].get("arguments", {})
            if name == "patch_dna":
                key = f"{name}:{args.get('target_group')}:{args.get('gene_idx')}"
            elif name == "exec_bin":
                key = f"{name}:{args.get('kernel_id')}:{args.get('intensity')}"
            elif name == "emit_mesh":
                key = f"{name}:{args.get('format')}"
            elif name == "set_field":
                key = f"{name}:{args.get('field')}"
            elif name == "step":
                key = f"{name}:{args.get('ticks')}"
            else:
                key = name
        buckets.setdefault(key, []).append(ex)

    rng = random.Random(seed)
    chosen = []
    for k in sorted(buckets.keys()):
        items = buckets[k]
        rng.shuffle(items)
        cap = max(1, int(round(max_per_class * abstain_ratio))) if k.startswith("abstain:") else max_per_class
        chosen.extend(items[:cap])
    rng.shuffle(chosen)
    return chosen


def compact_reasoning(ex: dict) -> str:
    """Compress verbose <think> trace into a 2-char canonical decision token matching libcactus <think> prefix."""
    ans = ex.get("answers") or []
    if not ans:
        return "no"
    c = ans[0]
    name = c.get("name", "")
    a = c.get("arguments") or {}
    if name == "patch_dna":
        g = a.get("gene_idx")
        return f"p{g}" if g in (0, 3, 5) else "pd"
    if name == "set_field":
        f = a.get("field")
        return f"f{f}" if f in (0, 1, 2, 3) else "sf"
    if name == "exec_bin":
        kid = a.get("kernel_id", "")
        if kid == "advect_fast":
            return "e9" if float(a.get("intensity", 0.6)) >= 0.8 else "e6"
        if kid == "grn_boost":
            return "eg"
        return "eb"
    if name == "step":
        return "s2" if int(a.get("ticks", 1000)) >= 1500 else "s1"
    if name == "emit_mesh":
        return "mg" if a.get("format") == "glb" else "mo"
    return "ok"


def encode_list(tokenizer, examples: list[dict], max_len: int, no_think: bool = False, short_think: bool = False):
    seqs, masks = [], []
    for ex in examples:
        if no_think:
            item = {**ex, "reasoning": ""}
        elif short_think:
            item = {**ex, "reasoning": compact_reasoning(ex)}
        else:
            item = ex
        ids, mask = _encode(tokenizer, item, max_len)
        seqs.append(ids)
        masks.append(mask)
    return np.array(seqs, np.int32), np.array(masks, np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--val", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--max-per-class", type=int, default=64)
    parser.add_argument("--val-per-class", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--max-len", type=int, default=640)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-think", action="store_true", help="Omit <think> block (only for runtimes without forced <think> prefix)")
    parser.add_argument("--short-think", action="store_true", help="Use ultra-compact 2-char <think> decision token matching libcactus prefix")
    parser.add_argument("--init-lora", type=str, default="", help="Optional existing LoRA .safetensors to continue training from")
    parser.add_argument("--abstain-ratio", type=float, default=1.0, help="Relative cap multiplier for abstain buckets (e.g. 0.5 prevents abstain collapse)")
    parser.add_argument("--out-lora", type=str, required=True)
    parser.add_argument("--out-cact", type=str, required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"=== DIRECT {args.layers}-LAYER RUNG LoRA FINE-TUNING (no_think={args.no_think}, short_think={args.short_think}) ===", flush=True)

    params, config, _ = load_checkpoint(args.checkpoint, return_run=True)
    if ConfidenceHead.key in params:
        params = {k: v for k, v in params.items() if k != ConfidenceHead.key}

    # Slice checkpoint to target rung BEFORE training so all LoRA gradients optimize this exact depth!
    params, config = rung(params, config, args.layers)
    config.dtype = "float32"
    params = jax.tree.map(lambda a: np.asarray(a).astype(np.float32), params)
    backend = jax.default_backend()
    if backend == "cpu":
        config.flash = False
        config.remat = False
        config.scan_unroll = config.num_layers
    params = jax.device_put(params)

    tokenizer = get_tokenizer(config.vocab_size)
    train_ex = select_stratified(args.train, args.max_per_class, args.seed, abstain_ratio=args.abstain_ratio)
    val_ex = select_stratified(args.val, args.val_per_class, args.seed + 100, abstain_ratio=1.0)

    # Fit exact max_len rounded up to multiple of 16 (no wasted padding, zero target truncation!)
    longest = 0
    for ex in train_ex[:128]:
        item = {**ex, "reasoning": ""} if args.no_think else ({**ex, "reasoning": compact_reasoning(ex)} if args.short_think else ex)
        ids, _ = _encode(tokenizer, item, args.max_len)
        nz = sum(1 for x in ids if x != 0)
        longest = max(longest, nz)
    seq_len = min(args.max_len, ((longest + 15) // 16) * 16 + 16)
    tr_seqs, tr_masks = encode_list(tokenizer, train_ex, seq_len, no_think=args.no_think, short_think=args.short_think)
    va_seqs, va_masks = encode_list(tokenizer, val_ex, seq_len, no_think=args.no_think, short_think=args.short_think)
    assert tr_masks.sum(axis=1).min() >= 1.0, f"Target tokens truncated at seq_len={seq_len}; increase --max-len!"
    assert va_masks.sum(axis=1).min() >= 1.0, f"Val target tokens truncated at seq_len={seq_len}; increase --max-len!"

    print(
        f"  backend={backend} | depth={config.num_layers}L | train={len(tr_seqs)} | val={len(va_seqs)} | seq_len={seq_len}",
        flush=True,
    )

    model = SimpleAttentionNetwork(config)
    configure_deploy(
        act_bits=getattr(config, "act_bits", 8),
        kv_bits=getattr(config, "kv_bits", 8),
    )

    paths = lora_target_paths(params)
    scale = args.lora_alpha / args.lora_rank
    if args.init_lora:
        ad = read_adapter(args.init_lora)
        lora = {
            tuple(k.split("/")): {
                "A": jnp.asarray(v["A"], dtype=jnp.float32),
                "B": jnp.asarray(v["B"], dtype=jnp.float32),
            }
            for k, v in ad["lora"].items()
        }
        if ad.get("scale"):
            scale = float(ad["scale"])
        print(f"  resumed LoRA from {args.init_lora} (scale={scale:g}, groups={len(lora)})", flush=True)
    else:
        lora = init_lora(params, paths, args.lora_rank, jax.random.PRNGKey(args.seed))
    print(
        f"  numerics=CQ W{WEIGHT_BITS} STE + A8 | lora rank={args.lora_rank} alpha={args.lora_alpha:g} groups={len(paths)}",
        flush=True,
    )

    eff_batch = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, len(tr_seqs) // eff_batch)
    total_steps = args.epochs * steps_per_epoch
    warmup = max(2, total_steps // 10)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.lr,
        warmup_steps=warmup,
        decay_steps=max(total_steps, warmup + 1),
        end_value=args.lr * 0.05,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule, weight_decay=args.weight_decay),
    )
    opt_state = optimizer.init(lora)

    def loss_fn(lora_p, ids, mask):
        merged = cq_ste_params(merge_lora(params, lora_p, scale), WEIGHT_BITS)
        logits = model.apply({"params": merged}, ids, quant=True)
        logits, targets, mask = logits[:, :-1], ids[:, 1:], mask[:, 1:]
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
        return (ce * mask).sum() / jnp.maximum(mask.sum(), 1.0)

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))
    eval_fn = jax.jit(loss_fn)

    @jax.jit
    def apply_grads(lora_p, opt_s, grads):
        updates, new_opt_s = optimizer.update(grads, opt_s, lora_p)
        return optax.apply_updates(lora_p, updates), new_opt_s

    print(
        f"  schedule: {total_steps} opt steps ({args.epochs} epochs, micro_bs={args.batch_size}, grad_accum={args.grad_accum}, lr={args.lr})",
        flush=True,
    )

    np_rng = np.random.default_rng(args.seed)
    if args.init_lora:
        init_val_losses = [
            float(eval_fn(lora, jnp.asarray(va_seqs[i : i + args.batch_size]), jnp.asarray(va_masks[i : i + args.batch_size])))
            for i in range(0, len(va_seqs), args.batch_size)
        ]
        best_val = float(np.mean(init_val_losses))
        best_lora = jax.tree.map(lambda x: np.array(x), lora)
        print(f"  initial resumed val_loss={best_val:.4f}", flush=True)
    else:
        best_val = float("inf")
        best_lora = lora
    no_improve = 0
    opt_step = 0

    for epoch in range(args.epochs):
        order = np_rng.permutation(len(tr_seqs))
        ep_losses = []
        for s in range(0, len(tr_seqs) - eff_batch + 1, eff_batch):
            acc_grads = None
            acc_loss = 0.0
            for g in range(args.grad_accum):
                idx = order[s + g * args.batch_size : s + (g + 1) * args.batch_size]
                loss, grads = grad_fn(lora, jnp.asarray(tr_seqs[idx]), jnp.asarray(tr_masks[idx]))
                acc_loss += float(loss) / args.grad_accum
                if acc_grads is None:
                    acc_grads = jax.tree.map(lambda x: x / args.grad_accum, grads)
                else:
                    acc_grads = jax.tree.map(lambda a, b: a + b / args.grad_accum, acc_grads, grads)
            lora, opt_state = apply_grads(lora, opt_state, acc_grads)
            opt_step += 1
            ep_losses.append(acc_loss)
            if opt_step % max(1, total_steps // 20) == 0 or opt_step == 1:
                elapsed = time.perf_counter() - t_start
                print(
                    f"  step {opt_step:3d}/{total_steps} | loss={acc_loss:.4f} | elapsed={elapsed:.1f}s",
                    flush=True,
                )

        val_losses = [
            float(eval_fn(lora, jnp.asarray(va_seqs[i : i + args.batch_size]), jnp.asarray(va_masks[i : i + args.batch_size])))
            for i in range(0, len(va_seqs), args.batch_size)
        ]
        val_mean = float(np.mean(val_losses))
        tr_mean = float(np.mean(ep_losses)) if ep_losses else 0.0
        print(
            f"  epoch {epoch + 1}/{args.epochs} | train_loss={tr_mean:.4f} | val_loss={val_mean:.4f}",
            flush=True,
        )
        if val_mean < best_val - 1e-4:
            best_val = val_mean
            best_lora = jax.tree.map(lambda x: np.array(x), lora)
            no_improve = 0
            # Persist best adapter immediately on each validation improvement
            os.makedirs(os.path.dirname(os.path.abspath(args.out_lora)), exist_ok=True)
            write_adapter(
                args.out_lora,
                {
                    "lora": {
                        "/".join(k): {"A": np.asarray(v["A"]), "B": np.asarray(v["B"])}
                        for k, v in best_lora.items()
                    },
                    "scale": scale,
                    "base": args.checkpoint,
                    "rank": args.lora_rank,
                    "seed": args.seed,
                },
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  early stopping triggered at epoch {epoch + 1} (best val_loss={best_val:.4f})", flush=True)
                break

    # Restore best LoRA weights, save adapter, merge and export quantized W4A8 .cact archive
    best_lora_jnp = jax.tree.map(jnp.asarray, best_lora)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_lora)), exist_ok=True)
    write_adapter(
        args.out_lora,
        {
            "lora": {
                "/".join(k): {"A": np.asarray(v["A"]), "B": np.asarray(v["B"])}
                for k, v in best_lora.items()
            },
            "scale": scale,
            "base": args.checkpoint,
            "rank": args.lora_rank,
            "seed": args.seed,
        },
    )
    merged_params = merge_lora(params, best_lora_jnp, scale)
    base_archive = fetch.fetch_weights(3, force=False)
    info = write_export(
        merged_params,
        config,
        args.out_cact,
        bits=WEIGHT_BITS,
        tokenizer=read_tokenizer_blob(base_archive),
        kv_window=effective_kv_window(config),
    )
    total_s = time.perf_counter() - t_start
    print(
        f"  exported {info['path']} ({info['bytes'] / (1024*1024):.2f} MiB, {info['tensors']} tensors, W{WEIGHT_BITS}A8) in {total_s:.1f}s (best_val={best_val:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
