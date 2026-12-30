"""Turn the recorded final test into the files behind the demo page (docs/). Nothing is edited: every step is what the models wrote."""
import json, pathlib, re, shutil
from agent import CALL
from score import final, mark

ROOT = pathlib.Path(__file__).parents[1]
RUN, OUT = ROOT / "results/final/download2", ROOT / "docs"


def shown(q):
    a, u = q["answer"], q["unit"]
    if u == "none": return "Not in the reports"
    if u in ("name", "year"): return str(a)
    if u == "usd_m": return f"{'-' if a < 0 else ''}${abs(a):,.1f} million"
    return f"{a:.1f}%" if u == "%" else f"{a:.2f}"


def steps(messages):
    out = []
    for m in messages[2:]:
        t = m["content"]
        if m["role"] == "assistant":
            c = CALL.search(t)
            s = {"note": (t[: c.start()] if c else t).strip()}
            try: call = json.loads(c[1]) if c else {}
            except json.JSONDecodeError: call = {}
            if call.get("name") == "search_report" and "query" in call: s |= {"k": "search", "company": str(call.get("company", "")), "query": str(call["query"])}
            elif call.get("name") == "calculator" and "expression" in call: s |= {"k": "calc", "expr": str(call["expression"])}
            elif c: s = {"k": "text", "note": t.strip()}
            else: s["k"] = "text"
            out.append(s)
        else:
            r = re.search(r"<result>\n(.*)\n</result>", t, re.S)[1]
            p = re.split(r"\n\n\[\d\] ", r)
            out.append({"k": "result", "text": p[0], "passages": p[1:]})
    return out


def main():
    shutil.rmtree(OUT / "runs", ignore_errors=True); (OUT / "runs").mkdir(parents=True)
    index = []
    for part, name in (("final", "everyday"), ("test", "standard")):
        qs = json.load(open(ROOT / f"data/questions_{part}.json"))
        rec = {n: json.load(open(RUN / f"{part}_{n}.json")) for n in ("trained", "untrained")}
        for i, q in enumerate(qs):
            row, run = {"id": q["id"], "set": name, "type": q["type"], "q": q["question"], "a": shown(q)}, {}
            for n, k in (("trained", "t"), ("untrained", "u")):
                r = rec[n][i]; assert r["id"] == q["id"] and mark(q, r["output"]) == r["mark"]
                row[k], row[k + "a"] = r["mark"], final(r["output"]); run[n] = steps(r["messages"])
            index.append(row)
            json.dump(run, open(OUT / "runs" / f"{q['id']}.json", "w"), ensure_ascii=False, separators=(",", ":"))
    json.dump(index, open(OUT / "index.json", "w"), ensure_ascii=False, separators=(",", ":"))
    for s in ("standard", "everyday"):
        x = [r for r in index if r["set"] == s]; print(s, len(x), *(sum(r[k] == "correct" for r in x) for k in "tu"))


if __name__ == "__main__":
    main()
