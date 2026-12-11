"""Evaluate base model (zero-shot and few-shot prompts) and the LoRA model on FinQA test questions.

Metrics:
  execution accuracy - the program runs and its result matches the gold answer (0.1% tolerance)
  valid program rate - the output parses and runs at all
  exact program match - identical to the annotated program (strict; many correct programs differ)

    python src/evaluate.py --n 400 --which base_zero base_few lora
"""
import argparse
import json
import time

from data import chat, load, sample
from executor import execute, same_answer
from model_utils import ROOT, generate, load_base, load_finetuned


def norm(p):
    return "".join(p.split()).rstrip(".")


def run(tok, model, examples, few_shot, bs=8):
    preds = []
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        preds += generate(tok, model, [chat(e, few_shot=few_shot) for e in chunk])
        print(f"  {min(i + bs, len(examples))}/{len(examples)}", flush=True)
    rows = []
    for e, p in zip(examples, preds):
        val = execute(p)
        rows.append({"id": e["id"], "question": e["question"], "gold_program": e["program"], "pred_program": p,
                     "gold": e["answer"], "pred": val, "valid": val is not None,
                     "correct": same_answer(val, e["answer"]), "exact": norm(p) == norm(e["program"]),
                     "steps": e["program"].count("(")})
    return rows


def summary(rows):
    n = len(rows)
    by = {}
    for k in sorted({r["steps"] for r in rows}):
        sub = [r for r in rows if r["steps"] == k]
        by[str(k)] = {"n": len(sub), "exec_acc": round(sum(r["correct"] for r in sub) / len(sub), 4)}
    return {"n": n, "exec_acc": round(sum(r["correct"] for r in rows) / n, 4),
            "valid_rate": round(sum(r["valid"] for r in rows) / n, 4),
            "exact_match": round(sum(r["exact"] for r in rows) / n, 4), "by_steps": by}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--which", nargs="+", default=["base_zero", "base_few", "lora"])
    ap.add_argument("--adapter", default="results/lora_adapter")
    args = ap.parse_args()
    test = sample(load("test"), args.n, seed=123)
    path = ROOT / "results" / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    for which in args.which:
        t0 = time.time()
        print("evaluating", which, flush=True)
        tok, model = load_finetuned(ROOT / args.adapter) if which == "lora" else load_base()
        rows = run(tok, model, test, few_shot=(which == "base_few"))
        metrics[which] = summary(rows) | {"minutes": round((time.time() - t0) / 60, 1)}
        (ROOT / "results" / f"predictions_{which}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        path.write_text(json.dumps(metrics, indent=1))
        print(which, metrics[which], flush=True)


if __name__ == "__main__":
    main()
