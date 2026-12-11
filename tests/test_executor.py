import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from executor import execute, parse, same_answer


def test_two_step_program():
    assert abs(execute("subtract(5829, 5735), divide(#0, 5735)") - 94 / 5735) < 1e-12


def test_constants_and_yes_no():
    assert execute("add(const_100, 2)") == 102
    assert execute("multiply(const_m1, 3)") == -3
    assert execute("greater(5, 3)") == "yes"


def test_bad_programs_return_none():
    for bad in ["", "divide(1, 0)", "sum(1, 2)", "add(1, 2) add(3, 4)", "add(#3, 1)", "hello"]:
        assert execute(bad) is None, bad


def test_parse_steps():
    assert parse("add(1, 2), multiply(#0, 3)") == [("add", "1", "2"), ("multiply", "#0", "3")]


def test_same_answer_tolerance():
    assert same_answer(0.25004, 0.25)
    assert not same_answer(0.26, 0.25)
    assert same_answer("yes", "yes") and not same_answer(1.0, "yes")
