# FinQA LoRA Fine-tune

**Teaching a small language model to answer questions about company financial reports, by fine-tuning it with LoRA to write a short calculation that Python then runs.**

Small models are bad at arithmetic. So instead of asking Qwen2.5-0.5B for the answer, I ask it for a *program*, such as

```
subtract(5829, 5735), divide(#0, 5735)
```

and a 60-line executor computes the number. I fine-tuned the model with LoRA on 800 questions from FinQA (real questions about S&P 500 earnings reports) and compared it with the same model prompted with instructions and worked examples.

![Accuracy](figures/accuracy.png)

## Main findings

- **Prompting alone does not work at this size.** The base model gets **1%** of test questions right with instructions only, and **2%** with two worked examples. Most of its programs do not even run (only 4% and 11% are valid): it invents operations like `add(a, b, c, d)` or puts maths inside the arguments.
- **LoRA fine-tuning on 800 examples raises accuracy to 55.7%**, and **99%** of its programs run. It trains only **8.8M of 503M parameters (1.75%)**, in **73 minutes on a 2-core CPU** with no GPU.
- **It learned the format and simple reasoning, not long reasoning.** It gets 63% of one-step questions and 58% of two-step questions right, but only 2 of 31 questions that need three or more steps.
- **Most remaining errors are reasoning errors, not format errors.** Of the 133 wrong answers: 68 use the wrong number of steps, 40 pick the wrong numbers from the evidence, 22 use the right numbers in the wrong order or with the wrong operation, and only 3 are unrunnable.

## Results

300 test questions sampled from the FinQA test split (seed 123), the same for every model. A prediction is correct if its program runs and the result matches the annotated answer (within 0.1%, or equal after rounding to 5 decimals, which is how FinQA stores answers).

| Model | Correct answer | Program runs | Same program as the annotators |
|---|---|---|---|
| Base Qwen2.5-0.5B-Instruct, instructions only | 1.0% | 3.7% | 1.0% |
| Base model, instructions + 2 worked examples | 2.0% | 11.3% | 1.7% |
| **LoRA fine-tuned (800 training questions, 1 epoch)** | **55.7%** | **99.0%** | **52.0%** |

With 300 questions, the 95% confidence interval on 55.7% is roughly ±5.6 points.

**By length of the annotated program (LoRA model):**

| Steps in the gold program | Questions | Correct |
|---|---|---|
| 1 | 164 | 63.4% |
| 2 | 105 | 58.1% |
| 3 | 19 | 10.5% |
| 4–5 | 12 | 0% |

![Accuracy by steps](figures/accuracy_by_steps.png)

Full numbers: [`results/metrics.json`](results/metrics.json). Every prediction: `results/predictions_*.jsonl`.

## Typical errors

| Error | Example question | Annotated program | Model's program |
|---|---|---|---|
| Stops early on a long question | Difference in 5-year return between UPS and the Dow Jones Transportation index | five steps | `subtract(121.46, 100), divide(#0, 100)` (only UPS's return) |
| Wrong number picked | Operating expenses in 2006, given they were 9% of something | `divide(242, 9%)` | `subtract(242, const_100)` |
| Right numbers, wrong order | Change in impairment charges from 2013 to 2014 | `subtract(11.2, 15.9)` | `subtract(15.9, 11.2)` |

The order error is partly the dataset's ambiguity: "change between 2014 and 2013" can be read either way.

## How it works

**Data.** [FinQA](https://github.com/czyssrs/FinQA) (Chen et al., EMNLP 2021) has 8,281 questions written by finance experts about earnings reports, each with an annotated program. I use the *gold evidence* setting: the model sees the question plus the sentences and table rows the annotators marked as needed, not the whole report. I drop the 3% of questions that need whole-column table operations (`table_sum`, `table_average`, ...), leaving 6,053 train and 1,108 test questions.

**Prompt.** A system message lists the six allowed operations (`add`, `subtract`, `multiply`, `divide`, `exp`, `greater`) and the `#n` notation for earlier results, then the evidence and the question. The few-shot baseline adds two worked examples.

**Fine-tuning** ([`src/train.py`](src/train.py)):

| Setting | Value |
|---|---|
| Base model | Qwen2.5-0.5B-Instruct |
| LoRA | rank 16, alpha 32, dropout 0.05, on all attention and MLP projections (q, k, v, o, gate, up, down) |
| Trainable parameters | 8,798,208 of 502,830,976 (1.75%) |
| Data | 800 random training questions, 1 epoch, batch size 2 (400 steps) |
| Optimiser | AdamW, learning rate 2e-4, 20 warm-up steps, cosine decay, gradient clipping 1.0 |
| Loss | Cross-entropy on the program tokens only; prompt tokens are masked out (label -100) |
| Memory | Gradient checkpointing, so it fits in 7 GB of RAM |
| Hardware / time | 2 CPU cores, no GPU, 73 minutes |

![Training loss](figures/training_loss.png)

**Evaluation** ([`src/evaluate.py`](src/evaluate.py)): greedy decoding, up to 48 new tokens, first line only. The LoRA weights are merged into the base model for faster generation. The executor ([`src/executor.py`](src/executor.py)) reproduces the dataset's own answers for 100% of the gold programs used here (checked in `tests/`).

## Limitations

- **Gold evidence is given.** A real system would first have to find the right sentences and table rows in a 100-page report. This project only measures the reasoning step.
- **Small model, small training run.** 0.5B parameters, 800 examples, one epoch, one seed, because training ran on a CPU. More data or a 1.5B–3B model would very likely do better, especially on multi-step questions.
- **No comparison with large API models** (such as GPT-4-class models), which would need an API key and would almost certainly score higher. The point here is what a tiny local model can learn.
- **Table operations are excluded** (3% of FinQA).
- **One test sample of 300 questions.** The difference between the base model and the fine-tuned one is far larger than the uncertainty, but small differences in the by-step table are not meaningful.

## What I would try next

- Train on all 6,053 questions, and compare 200 / 800 / 6,000 examples to see how accuracy grows with data.
- Try LoRA rank 4 vs 16 vs 64.
- Add the retrieval step, so the model has to find the evidence itself.
- Self-consistency: sample several programs and take the most common answer.

## Run it yourself

```bash
pip install -r requirements.txt
bash scripts/download_data.sh                 # FinQA into data/raw/
pytest -q                                     # executor and data checks
python src/train.py --n 800 --epochs 1        # ~75 min on 2 CPU cores; much faster on a GPU
python src/evaluate.py --n 300 --which base_zero base_few lora
python scripts/make_figures.py
```

The base model downloads from Hugging Face (`Qwen/Qwen2.5-0.5B-Instruct`); set `BASE_MODEL` to a local folder to use a copy.

| File | What it does |
|---|---|
| `src/data.py` | Loads FinQA, builds the prompts, drops table-operation questions |
| `src/executor.py` | Parses and runs FinQA programs; compares answers |
| `src/train.py` | LoRA fine-tuning with prompt-token masking |
| `src/evaluate.py` | Generates programs and scores them |
| `src/model_utils.py` | Model loading, LoRA merging and batched generation |

Built with Python, PyTorch, Hugging Face Transformers and PEFT.

Dataset: FinQA, Chen et al., "FinQA: A Dataset of Numerical Reasoning over Financial Data", EMNLP 2021 (MIT licence).
