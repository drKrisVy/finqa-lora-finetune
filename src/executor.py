"""Run a FinQA program such as `subtract(5829, 5735), divide(#0, 5735)` and return its number.

The model only writes the program; this code does the arithmetic, so the model never has to
do multi-digit maths in its head. Supported ops: add, subtract, multiply, divide, greater, exp.
"""
import re

OPS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b,
    "exp": lambda a, b: a ** b,
    "greater": lambda a, b: "yes" if a > b else "no",
}
STEP = re.compile(r"\s*([a-z_]+)\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)\s*")


def _arg(tok, prev):
    tok = tok.strip()
    if tok.startswith("#"):
        return prev[int(tok[1:])]
    if tok.startswith("const_"):
        tok = tok[len("const_"):]
        return -1.0 if tok == "m1" else float(tok)
    tok = tok.replace("$", "").replace(",", "")
    if tok.endswith("%"):                      # FinQA convention: 9% means 0.09
        return float(tok[:-1]) / 100
    return float(tok)


def parse(program):
    """Split a program into (op, arg1, arg2) steps. Raises ValueError if malformed."""
    program = program.strip().rstrip(".")
    if program.endswith(", EOF"):
        program = program[:-5]
    steps, pos = [], 0
    while pos < len(program):
        m = STEP.match(program, pos)
        if not m or m.group(1) not in OPS:
            raise ValueError(f"cannot parse at: {program[pos:pos + 30]!r}")
        steps.append(m.groups())
        pos = m.end()
        if pos < len(program):
            if program[pos] != ",":
                raise ValueError(f"expected ',' at: {program[pos:pos + 30]!r}")
            pos += 1
    if not steps:
        raise ValueError("empty program")
    return steps


def execute(program):
    """Return the program's result (float or 'yes'/'no'), or None if it can't be run."""
    try:
        prev = []
        for op, a, b in parse(program):
            prev.append(OPS[op](_arg(a, prev), _arg(b, prev)))
        return prev[-1]
    except (ValueError, IndexError, ZeroDivisionError, OverflowError, TypeError):
        return None


def same_answer(pred, gold, rel_tol=1e-3):
    """True if two executed answers match (yes/no exactly, numbers within 0.1% relative)."""
    if pred is None or gold is None:
        return False
    if isinstance(gold, str) or isinstance(pred, str):
        return str(pred) == str(gold)
    if round(pred, 5) == round(gold, 5):        # FinQA stores answers rounded to 5 decimals
        return True
    if gold == 0:
        return abs(pred) < 1e-6
    return abs(pred - gold) / abs(gold) <= rel_tol
