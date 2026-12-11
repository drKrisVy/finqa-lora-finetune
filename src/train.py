"""LoRA fine-tuning of Qwen2.5-0.5B-Instruct to write FinQA programs.

Only the answer (program) tokens are trained on; the prompt tokens are masked out of the loss.

    python src/train.py --n 800 --epochs 1
"""
import argparse
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model

from data import chat, load, sample
from model_utils import ROOT, load_base


def encode(tok, ex, max_len):
    prompt = tok.apply_chat_template(chat(ex), tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(ex["program"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p_ids + t_ids)[-max_len:]
    labels = ([-100] * len(p_ids) + t_ids)[-max_len:]
    return ids, labels


def batches(items, bs, pad_id):
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        L = max(len(x[0]) for x in chunk)
        ids = torch.full((len(chunk), L), pad_id)
        lab = torch.full((len(chunk), L), -100)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, (a, b) in enumerate(chunk):
            ids[j, :len(a)] = torch.tensor(a)
            lab[j, :len(b)] = torch.tensor(b)
            att[j, :len(a)] = 1
        yield ids, att, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800, help="training examples")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--out", default="results/lora_adapter")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok, model = load_base()
    # CPU-only box with 7 GB RAM: recompute activations in the backward pass instead of storing them
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)", flush=True)

    data = [encode(tok, ex, args.max_len) for ex in sample(load("train"), args.n, args.seed)]
    data.sort(key=lambda x: len(x[0]))                      # similar lengths per batch -> less padding
    steps_per_epoch = math.ceil(len(data) / args.bs)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))

    model.train()
    log, step, t0 = [], 0, time.time()
    for epoch in range(args.epochs):
        order = list(batches(data, args.bs, tok.pad_token_id))
        random.shuffle(order)
        for ids, att, lab in order:
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            log.append({"step": step, "loss": round(loss.item(), 4)})
            if step % 10 == 0 or step == total_steps:
                el = time.time() - t0
                print(f"step {step}/{total_steps} loss {loss.item():.3f} "
                      f"elapsed {el / 60:.1f} min, eta {el / step * (total_steps - step) / 60:.1f} min", flush=True)

    out = ROOT / args.out
    model.save_pretrained(out)
    (ROOT / "results" / "train_log.json").write_text(json.dumps(
        {"args": vars(args), "trainable_params": trainable, "total_params": total,
         "minutes": round((time.time() - t0) / 60, 1), "loss": log}, indent=1))
    print("saved adapter to", out)


if __name__ == "__main__":
    main()
