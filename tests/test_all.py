import json, pathlib, sys
R = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(R / "src"))
from concepts import shows
from score import mark
from tools import calculator, passages, tidy
Q = {s: json.load(open(R / f"data/questions_{s}.json")) for s in ("train", "val", "test")}
SP = json.load(open(R / "data/splits.json"))
m = lambda y: {"unit": "usd_m", "answer": y}

def test_no_company_in_two_splits():
    a, b, c = (set(SP[s]) for s in ("train", "val", "test"))
    assert not (a & b or a & c or b & c)
    for s, qs in Q.items():
        assert all(x in SP[s] for q in qs for x in q["companies"])
def test_questions_unique():
    t = [q["question"] for qs in Q.values() for q in qs]; assert len(t) == len(set(t))
def test_missing_outside_names_not_reused():
    out = {s: {q["question"] for q in qs if q["type"] == "missing" and not q["companies"]} for s, qs in Q.items()}
    assert not out["train"] & out["test"]
def test_shows():
    assert shows("| Sales | (48,875) |", -48875000) and shows("| Cash | $54.2 |", 54.2e6) and shows("| Rev | 1.25 |", 1.25e9 * 1e0) is False
    assert not shows("| Sales | 48,875 |", 48876000)
def test_marking():
    assert mark(m(-40.635), "ANSWER: -40.6") == "correct" and mark(m(-40.635), "ANSWER: (40.6)") == "correct" and mark(m(-40.635), "ANSWER: 40.6") == "wrong"
    assert mark(m(7323), "x\nANSWER: $7,323 million") == "correct" and mark(m(7323), "7323") == "no answer" and mark(m(7323), "ANSWER: 7,323,000") == "wrong"
    assert mark(m(5), "ANSWER: NOT AVAILABLE") == "declined" and mark({"unit": "none", "answer": None}, "ANSWER: not available") == "correct"
    assert mark({"unit": "none", "answer": None}, "ANSWER: 12") == "wrong"
    assert mark({"unit": "none", "answer": None}, "NOT AVAILABLE") == "correct" and mark(m(5), "NOT AVAILABLE.") == "declined"
    c = {"unit": "name", "answer": "Avista Corp", "options": ["Avista Corp", "Whirlpool Corp"]}
    assert mark(c, "ANSWER: Avista") == "correct" and mark(c, "ANSWER: Whirlpool Corp") == "wrong" and mark(c, "ANSWER: Avista Corp or Whirlpool Corp") == "wrong"
    assert mark({"unit": "%", "answer": 6.62}, "ANSWER: 6.6%") == "correct"
def test_correct_answers_mark_correct():
    for qs in Q.values():
        for q in qs:
            a = "NOT AVAILABLE" if q["unit"] == "none" else q["answer"] if q["unit"] == "name" else f"{q['answer']:.2f}"
            assert mark(q, f"ANSWER: {a}") == "correct", q
def test_calculator():
    assert calculator("(1,200 - 1000)/1000*100") == "20" and calculator("1/0").startswith("Error") and calculator("__import__('os')").startswith("Error") and calculator("9**9**9").startswith("Error")
def test_passages_keep_header():
    t = "(in millions)\n| | 2025 | 2024 |\n| --- | --- | --- |\n" + "\n".join(f"| Item number {i} | \u200b | {i} | {i} |" for i in range(300))
    p = passages(t); assert len(p) > 2 and all("2025" in x and "in millions" in x for x in p) and tidy("| a | \u200b |  | 5 |") == "| a | 5 |"
def test_agent_loop():
    from agent import solve
    class Lib:
        def search_report(self, c, q): return f"{c}: | Total assets | 500 |"
    def fake(batch):
        n = len(batch[0])
        return ['<tool>{"name":"search_report","company":"X","query":"total assets"}</tool> ANSWER: 1', '<tool>{bad}</tool>'] if n == 2 else \
               ['<tool>{"name":"calculator","expression":"500/2"}</tool>', "ANSWER: NOT AVAILABLE"] if n == 4 else ["ANSWER: 250"]
    r = solve([{"id": "a", "question": "q"}, {"id": "b", "question": "q"}], fake, Lib())
    assert r[0]["tools"] == ["search_report", "calculator"] and r[0]["output"] == "ANSWER: 250" and "ANSWER: 1" not in r[0]["messages"][2]["content"]
    assert r[1]["tools"] == ["error"] and r[1]["output"] == "ANSWER: NOT AVAILABLE"
def test_broken_calls():
    from agent import run_tool
    assert run_tool(None, '<tool>{"name": "calculator", "expression": "6 / 2"}></tool>') == ("calculator", "3")
    assert run_tool(None, '<tool>{"name": "calculator"')[0] == "error" and run_tool(None, "ANSWER: 5") is None
