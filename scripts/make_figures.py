"""Figures for the README from results/train_log.json and results/metrics.json.

    python scripts/make_figures.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.titlecolor": "#191919", "axes.titleweight": "bold"})
NAMES = {"base_zero": "Base model,\ninstructions only", "base_few": "Base model,\n+2 worked examples",
         "lora": "LoRA fine-tuned\n(800 examples)"}
COLORS = {"base_zero": "#8a8a8a", "base_few": "#257de0", "lora": "#f47230"}

# 1. training loss
log = json.loads((ROOT / "results" / "train_log.json").read_text())
loss = np.array([x["loss"] for x in log["loss"]])
k = 20
smooth = np.convolve(loss, np.ones(k) / k, mode="valid")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(np.arange(1, len(loss) + 1), loss, color="#f47230", alpha=0.25, lw=1, label="per step")
ax.plot(np.arange(k, len(loss) + 1), smooth, color="#f47230", lw=2, label=f"{k}-step average")
ax.set_xlabel("Training step (2 examples per step)")
ax.set_ylabel("Loss on the program tokens")
ax.set_yscale("log")
ax.set_title("Training loss", loc="left")
ax.grid(axis="y", color="#e7e7e7", lw=0.8, which="both")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "training_loss.png", dpi=160)

# 2. accuracy comparison
m = json.loads((ROOT / "results" / "metrics.json").read_text())
order = [k for k in ("base_zero", "base_few", "lora") if k in m]
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(len(order))
w = 0.36
acc = [100 * m[k]["exec_acc"] for k in order]
val = [100 * m[k]["valid_rate"] for k in order]
b1 = ax.bar(x - w / 2 - 0.01, acc, w, color=[COLORS[k] for k in order], label="Correct answer")
b2 = ax.bar(x + w / 2 + 0.01, val, w, color=[COLORS[k] for k in order], alpha=0.35, label="Program runs at all")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center",
                va="bottom", fontsize=9, color="#191919")
ax.set_xticks(x)
ax.set_xticklabels([NAMES[k] for k in order])
ax.set_ylim(0, 110)
ax.set_ylabel(f"% of {m[order[0]]['n']} test questions")
ax.set_title("Qwen2.5-0.5B on FinQA test questions", loc="left")
ax.grid(axis="y", color="#e7e7e7", lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(ROOT / "figures" / "accuracy.png", dpi=160)

# 3. by number of steps
if "lora" in m:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    steps = sorted(m["lora"]["by_steps"], key=int)
    for j, k in enumerate(order):
        vals = [100 * m[k]["by_steps"].get(s, {}).get("exec_acc", 0) for s in steps]
        ax.bar(np.arange(len(steps)) + (j - 1) * 0.27, vals, 0.25, color=COLORS[k],
               label=NAMES[k].replace("\n", " "))
    ax.set_xticks(np.arange(len(steps)))
    ax.set_xticklabels([f"{s} step{'s' if s != '1' else ''}\n(n={m['lora']['by_steps'][s]['n']})" for s in steps])
    ax.set_ylabel("Correct answers (%)")
    ax.set_title("Accuracy by length of the gold program", loc="left")
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "accuracy_by_steps.png", dpi=160)
print("figures written")
