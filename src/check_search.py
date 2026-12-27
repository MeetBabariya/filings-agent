"""How often does search return a table row that prints the answer? Usage: check_search.py split [tune]"""
import json, re, sys
import tools
from concepts import CONCEPTS, shows

split = sys.argv[1] if len(sys.argv) > 1 else "val"
qs = [q for q in json.load(open(tools.DATA / f"questions_{split}.json")) if q["type"] == "lookup"]
L = tools.Library(set(json.load(open(tools.DATA / "splits.json"))[split]))


def rank(q):
    acc = q["companies"][0]
    _, w, label, _ = next(v for v in CONCEPTS.values() if v[1] in q["question"])
    if acc not in memo:
        memo[acc] = [[r for r in p.split("\n") if r.startswith("|")] for p in L.docs[acc]]
    _, ps = L.search(L.meta[acc]["name"], w, 10)
    for i, p in enumerate(ps, 1):
        if any(re.search(label, r.split("|")[1], re.I) and shows(r, q["answer"] * 1e6) for r in p.split("\n") if r.startswith("|") and r.count("|") > 1):
            return i
    return 99


memo = {}
def report():
    r = [rank(q) for q in qs]
    return {k: round(sum(x <= k for x in r) / len(r), 3) for k in (1, 3, 5, 10)}, r


if len(sys.argv) > 2:
    for tools.B in (0.2, 0.5, 0.75):
        L.index.clear()
        for tools.TABLE in (1.35, 2.0):
            for tools.MAIN in (1.0, 1.5, 2.0, 3.0):
                print(tools.B, tools.TABLE, tools.MAIN, report()[0])
else:
    s, r = report()
    print(split, len(qs), s)
    for q, x in zip(qs, r):
        if x > 3: print("  missed:", x, q["question"][:120])
