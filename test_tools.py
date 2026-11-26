"""Tests with a fake model: no API key, no network, no cost.   Run: python3 -m pytest"""
import importlib.util
import json
from types import SimpleNamespace

import pytest

import eval as ev
import tools
from agent import run_agent, run_tool
from server import tool_schemas

needs_pint = pytest.mark.skipif(importlib.util.find_spec("pint") is None, reason="pint not installed")
needs_sympy = pytest.mark.skipif(importlib.util.find_spec("sympy") is None, reason="sympy not installed")

REACTOR = ("Uranium occurs in nature as UO2 with only 0.720% of the uranium atoms being 235U. A typical nuclear "
           "reactor consists of a cylindrical tank with a moderator and fuel channels. Estimate the rate of "
           "heat production in the pin per unit volume.")


# ---------------------------------------------------------------- the tools

def test_find_problem_finds_a_pasted_problem():
    best = tools.find_problem(REACTOR)[0]
    assert best["id"] == "ipho-2015_t3" and best["score"] > 0.6 and best["numbers_only_in_text"] == []


def test_find_problem_notices_changed_numbers():
    best = tools.find_problem(REACTOR.replace("0.720", "0.650"))[0]
    assert best["id"] == "ipho-2015_t3" and "0.650" in best["numbers_only_in_text"]


def test_find_problem_with_patterns_only():
    ids = [m["id"] for m in tools.find_problem(patterns=["neutron", "fuel pin"])]
    assert "ipho-2015_t3" in ids
    assert "error" in tools.find_problem(patterns=["(unclosed"])[0]


def test_get_problem_lists_parts_but_no_answers():
    p = tools.get_problem("ipho-2015_t3")
    assert p["parts"] and "answer_value" not in json.dumps(p)


def test_check_answer_needs_a_valid_part():
    assert "error" in tools.check_answer("ipho-2015_t3", 208.7, "MeV", part="Z9")


@needs_pint
def test_check_answer_converts_units_and_rejects_wrong_quantities():
    assert tools.check_answer("ipho-2015_t3", 208.7, "MeV", part="A1")["correct"]
    assert tools.check_answer("ipho-2015_t3", 0.2087, "GeV", part="A1")["correct"]
    assert not tools.check_answer("ipho-2015_t3", 300, "MeV", part="A1")["correct"]
    assert "wrong kind" in tools.check_answer("ipho-2015_t3", 208.7, "kg", part="A1")["reason"]


def test_tolerance_follows_the_rounding_of_the_official_value():
    assert tools.tolerance(1.7e29) > 0.02          # 2 digits: 1.65..1.75 is about 3%
    assert tools.tolerance(208.684) == 0.02


def test_math_tools_refuse_code():
    assert "error" in tools.evaluate("__import__('os').system('ls')", {})
    assert "error" in tools.sympy_solve(["x.real = 1"], ["x"])


@needs_sympy
def test_math_tools_solve_and_evaluate():
    solutions = tools.sympy_solve(["m*g*h = m*v^2/2"], ["v"])["solutions"]
    assert len(solutions) == 2
    assert abs(tools.evaluate("sqrt(2*g*h)", {"g": 9.8, "h": 20})["value"] - 19.799) < 0.01


def test_server_offers_every_tool_with_its_description():
    names = {t["function"]["name"] for t in tool_schemas()}
    assert names == set(tools.TOOL_FUNCTIONS)
    find = next(t for t in tool_schemas(["find_problem"]))
    assert "patterns" in find["function"]["parameters"]["properties"]


# ---------------------------------------------------------------- the agent loop

class FakeClient:
    """Replays a fixed list of replies and remembers what it was sent."""
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})   # a copy: the list grows later
        message = self.replies.pop(0)
        usage = SimpleNamespace(prompt_tokens=100, cost=0.001)
        finish = "tool_calls" if message.tool_calls else "stop"
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage)


class Msg:
    def __init__(self, content=None, tool_calls=None):
        self.content, self.tool_calls = content, tool_calls

    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content}


def call(name, arguments, call_id="c1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def test_the_loop_runs_a_tool_then_stops_at_the_answer():
    client = FakeClient([Msg(tool_calls=[call("find_problem", json.dumps({"text": REACTOR}))]),
                         Msg(content="It is IPhO 2015 problem 3.")])
    run = run_agent(client, REACTOR, use_skills=False)
    assert run["steps"] == 2 and run["tool_calls"] == 1 and "2015" in run["text"]
    assert "ipho-2015_t3" in client.requests[1]["messages"][-1]["content"]
    assert abs(run["cost"] - 0.002) < 1e-9


def test_a_cut_off_tool_call_is_explained_not_a_crash():
    client = FakeClient([Msg(tool_calls=[call("evaluate", '{"expression": "sqrt(2*g')]), Msg(content="ok")])
    run_agent(client, "?", use_skills=False)
    assert "cut off" in client.requests[1]["messages"][-1]["content"]


def test_the_step_limit_forces_a_final_answer_without_tools():
    endless = [Msg(tool_calls=[call("get_hint", '{"problem_id": "sample-001"}', f"c{i}")]) for i in range(3)]
    client = FakeClient(endless + [Msg(content="best guess")])
    run = run_agent(client, "?", use_skills=False, max_steps=3)
    assert run["end"] == "step limit" and run["text"] == "best guess"
    assert "tools" not in client.requests[-1]


def test_a_missing_answer_line_gets_one_reminder():
    client = FakeClient([Msg(content="let me think..."), Msg(content='FINAL_ANSWER: {"value": 1, "unit": "m"}')])
    run = run_agent(client, "?", use_skills=False, answer_line="FINAL_ANSWER")
    assert run["nudged"] and "FINAL_ANSWER" in run["text"]


def test_unknown_tools_and_bad_arguments_go_back_as_errors():
    assert "unknown tool" in run_tool("delete_everything", {})
    assert "error" in run_tool("get_problem", {"wrong_argument": 1})


# ---------------------------------------------------------------- the eval

def test_final_answer_with_several_parts_is_read():
    final = ev.parse_final('work...\nFINAL_ANSWER: {"A1": {"value": 208.7, "unit": "MeV"}}')
    assert ev.read_answer(final["A1"]) == {"value": 208.7, "unit": "MeV"}
    assert ev.parse_final("no answer here") is None


def test_unreliable_parts_are_not_graded():
    p = {"parts": [{"part": "A", "answer_in_statement": True}, {"part": "B", "uncertain": True}, {"part": "C"}]}
    assert [t["part"] for t in ev.targets(p)] == ["C"]


def test_wilson_interval():
    low, high = ev.wilson(31, 69)
    assert 0.33 < low < 0.35 and 0.56 < high < 0.58


def test_a_problem_with_no_gradable_parts_is_skipped():
    assert ev.targets({"id": "x", "parts": []}) == []
    assert ev.targets({"id": "y"}) == []


def test_check_answer_reads_no_unit_words():
    assert tools.clean_unit("dimensionless (γ)") == ""
    assert tools.clean_unit("none") == ""
    assert tools.clean_unit("W/(m^2 K)") == "W/(m^2 K)"
    assert tools.check_answer("ipho-2008_t2", 0.5168, "dimensionless (γ)", part="5.1")["correct"]



def test_math_tools_accept_what_models_write():
    assert tools.evaluate("v = sqrt(2*g*h)", {"g": 9.8, "h": 20})["value"] == tools.evaluate("sqrt(2*g*h)", {"g": 9.8, "h": 20})["value"]
    assert abs(tools.evaluate("2Z + 3e8", {"Z": 1})["value"] - (2 + 3e8)) < 1e-6      # 2Z = 2*Z, 3e8 stays
    assert abs(tools.evaluate("acos(0.5)")["value"] - 1.0471975512) < 1e-9             # values is optional
    assert "complex" in tools.evaluate("acos(2)")["error"]
    assert "exactly one" in tools.sympy_solve(["a = b = 0"], ["a"])["error"]
    assert "function call" in tools.sympy_solve(["T(z) = T0 - L*z"], ["T0"])["error"]
    solved = tools.sympy_solve(["m*g*h = m*v^2/2"], ["v"], {"g": 9.8, "h": 20, "m": 2})
    assert any(abs(float(x["v"]) - 19.79898987) < 1e-6 for x in solved["solutions"])
    assert tools.sympy_solve(["y = diff(x^3, x)"], ["y"])["solutions"][0]["y"] == "3*x**2"


def test_slow_math_is_stopped(monkeypatch):
    import time
    monkeypatch.setattr(tools.config, "MATH_SECONDS", 0.2)
    monkeypatch.setattr(tools, "_sympy", lambda: time.sleep(5))      # stands in for a sympy that never ends
    start = time.time()
    assert "took longer" in tools.evaluate("1 + 1")["error"]
    assert "took longer" in tools.sympy_solve(["x = 1"], ["x"])["error"]
    assert time.time() - start < 2


def test_find_problem_by_name():
    for text in ["hint for part A3 of IPhO 2020 problem 2", "ipho 2020 T2", "IPhO-2020 task 2", "ipho-2020_t2"]:
        assert tools.find_problem(text)[0]["id"] == "ipho-2020_t2", text
    assert tools.find_problem("IPhO 2017 problem 1")[0].get("id") != "ipho-2017_t1"   # not in the database


def test_get_hint_without_stored_hints_gives_the_official_line():
    hint = tools.get_hint("ipho-2020_t2", part="A3")
    assert hint["official_line_for_you_only"] and "never the final answer" in hint["note"]
    assert "no stored answer" in tools.get_hint("ipho-2020_t2", part="A1")["note"]


def test_check_answer_explains_a_part_without_a_number():
    assert "probably a formula" in tools.check_answer("ipho-2020_t2", 1.0, "m/s", part="A1")["error"]

