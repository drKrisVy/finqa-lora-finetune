import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from data import chat, load
from executor import execute, same_answer


def test_gold_programs_reproduce_dataset_answers():
    import json
    raw = {r["id"]: r for r in json.loads((pathlib.Path(__file__).resolve().parents[1] / "data/raw/test.json").read_text())}
    recs = load("test")
    ok = sum(same_answer(execute(r["program"]), raw[r["id"]]["qa"]["exe_ans"]) for r in recs)
    assert ok / len(recs) > 0.99


def test_chat_has_question_and_evidence():
    ex = load("test")[0]
    msgs = chat(ex, few_shot=True)
    assert msgs[0]["role"] == "system" and ex["question"] in msgs[-1]["content"]
    assert len(msgs) == 6   # system + 2 worked examples (user, assistant) + question
