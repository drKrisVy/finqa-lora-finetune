"""Turn FinQA records into (prompt, target program) pairs.

Setting: the model sees the question plus the report sentences and table rows that FinQA's
annotators marked as the evidence ("gold facts"). It does not have to find the evidence in the
whole report. Questions that need whole-column table operations (table_sum, table_average,
table_max, table_min; about 3% of FinQA) are left out, because the executor only handles
arithmetic on numbers that appear in the evidence.
"""
import json
import pathlib
import random

from executor import execute

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
TABLE_OPS = ("table_sum", "table_average", "table_max", "table_min")

INSTRUCTION = (
    "You answer questions about a company's financial report. Write a program that computes "
    "the answer using only these operations: add(a, b), subtract(a, b), multiply(a, b), "
    "divide(a, b), exp(a, b), greater(a, b). Separate steps with commas and refer to the "
    "result of step n as #n (counting from 0). Use numbers exactly as they appear in the "
    "evidence. Reply with the program only."
)

FEW_SHOT = [
    ("revenue was $ 120 million in 2018 and $ 150 million in 2019 .",
     "what was the percentage change in revenue from 2018 to 2019?",
     "subtract(150, 120), divide(#0, 120)"),
    ("total debt : 2017 = 4,500 ; 2016 = 3,000 ; operating income : 2017 = 900 ;",
     "what is the ratio of total debt to operating income in 2017?",
     "divide(4500, 900)"),
]


def evidence_text(qa):
    return "\n".join(v for _, v in sorted(qa["gold_inds"].items()))


def user_message(evidence, question):
    return f"Evidence:\n{evidence}\n\nQuestion: {question}"


def load(split):
    """Records for one split as dicts: id, evidence, question, program, answer."""
    out = []
    for rec in json.loads((RAW / f"{split}.json").read_text()):
        qa = rec["qa"]
        prog = qa["program"]
        if any(op in prog for op in TABLE_OPS):
            continue
        gold = execute(prog)
        if gold is None:
            continue
        out.append({"id": rec["id"], "evidence": evidence_text(qa), "question": qa["question"],
                    "program": prog, "answer": gold})
    return out


def chat(example, few_shot=False):
    """Chat messages for one example (system + optional worked examples + user)."""
    msgs = [{"role": "system", "content": INSTRUCTION}]
    if few_shot:
        for ev, q, p in FEW_SHOT:
            msgs += [{"role": "user", "content": user_message(ev, q)}, {"role": "assistant", "content": p}]
    msgs.append({"role": "user", "content": user_message(example["evidence"], example["question"])})
    return msgs


def sample(records, n, seed=0):
    rng = random.Random(seed)
    records = list(records)
    rng.shuffle(records)
    return records[:n]
