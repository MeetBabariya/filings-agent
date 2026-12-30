"""Write worked examples for the training questions: real searches, real calculations, checked final answers.

A small program plays the agent. It knows the right figure, but may only use it once a search has shown it.
Every example is replayed through the same loop as in testing and kept only if it is marked correct.
Usage: make_training.py [split] [limit]"""
import collections, datetime as dt, json, random, re, sys
import tools
from agent import solve
from concepts import CONCEPTS, NUM, RATIOS
from make_questions import annual
from score import mark

SHORT = {"revenue": "total revenue", "operating_income": "operating income", "net_income": "net income", "rnd": "research and development expense",
         "sga": "selling, general and administrative expense", "tax": "income tax expense", "cfo": "net cash provided by operating activities",
         "capex": "purchases of property, plant and equipment", "buybacks": "repurchase of common stock", "dividends": "dividends paid", "assets": "total assets",
         "current_assets": "total current assets", "current_liabilities": "total current liabilities", "equity": "total stockholders' equity",
         "cash": "cash and cash equivalents", "inventory": "inventories", "goodwill": "goodwill"}
STATEMENT = {**{k: "consolidated balance sheets" for k, v in CONCEPTS.items() if v[3] == "stock"},
             **{k: "consolidated statements of operations" for k in ("revenue", "operating_income", "net_income", "rnd", "sga", "tax")},
             **{k: "consolidated statements of cash flows" for k in ("cfo", "capex", "buybacks", "dividends")}}
UNIT = {1: "in dollars", 1e3: "in thousands", 1e6: "in millions", 1e9: "in billions"}
DATE = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}")
iso = lambda s: dt.datetime.strptime(s, "%B %d, %Y").date().isoformat()
nice = lambda e: f"{dt.date.fromisoformat(e):%B} {int(e[8:])}, {e[:4]}"


def printed(row, value):
    """The number as this row prints it, and the scale it is printed in."""
    for m in NUM.finditer(row):
        x, dec = float(m[1].replace(",", "") + (m[2] or "")), len(m[2] or ".") - 1
        for scale in UNIT:
            if (scale < 1e9 or dec >= 2) and x and abs(abs(value) / scale - x) <= 0.5 * 10**-dec + 1e-9 and abs(value) / scale >= 10:
                return x, m[1] + (m[2] or ""), scale


class Teacher:
    def __init__(self, lib, facts, rng):
        self.lib, self.facts, self.rng, self.alias = lib, facts, rng, {}

    def search(self, name, query):
        self.steps.append(self.note + "<tool>" + json.dumps({"name": "search_report", "company": name, "query": query}, ensure_ascii=False) + "</tool>")
        self.note = ""
        return self.lib.search(name, query)[1]

    def calc(self, expression):
        self.steps.append(self.note + "<tool>" + json.dumps({"name": "calculator", "expression": expression}) + "</tool>")
        self.note = ""
        return tools.calculator(expression)

    def read(self, acc, needs):
        """Search until every needed (concept, year end) has been shown. Returns signed printed values with their scale."""
        name, got = self.alias.get(acc, self.lib.meta[acc]["name"]), {}
        A = self.facts[acc]
        keys = list(dict.fromkeys(k for k, _ in needs))
        plans = [keys] if len({STATEMENT[k] for k in keys}) == 1 or self.rng.random() < .5 else [[k] for k in keys]
        queue = [", ".join(SHORT[k] for k in p) for p in plans]
        retried = set()
        while queue:
            ps = self.search(name, queue.pop(0))
            for i, p in enumerate(ps, 1):
                for r in p.split("\n"):
                    if not r.startswith("|") or r.count("|") < 3: continue
                    for k, e in needs:
                        if (k, e) not in got and re.search(CONCEPTS[k][2], r.split("|")[1], re.I):
                            hit = printed(r, A[k][e][0])
                            if hit: got[k, e] = (hit, i)
            if not queue:
                left = list(dict.fromkeys(k for k, e in needs if (k, e) not in got and k not in retried))
                if left:
                    k = left[0]; retried.add(k)
                    self.note = f"The passages do not show the {SHORT[k]} I need. I will search again.\n"
                    queue.append(f"{STATEMENT[k]} {SHORT[k]}")
        if len(got) < len(set(needs)):
            return None
        said = []
        for (k, e), ((x, txt, scale), i) in got.items():
            minus = "-" if A[k][e][0] < 0 else ""
            said.append(f"{SHORT[k]} {nice(e)}: {minus}{txt} ({UNIT[scale]}, passage {i})")
        self.note = f"{name}: " + "; ".join(said) + ".\n"
        num = lambda x: f"{x:.10g}"
        same = len({h[2] for h, _ in got.values()}) == 1
        return {q: (("-" if A[q[0]][q[1]][0] < 0 else "") + (num(h[0]) if same else num(h[0] * h[2] / 1e6)), h[2]) for q, (h, _) in got.items()}

    def play(self, q):
        self.steps, self.note = [], ""
        text = q["question"]; ends = [iso(m[0]) for m in DATE.finditer(text)]; acc = q["companies"]
        fmt = lambda v: f"{float(v):.2f}"
        if q["type"] == "missing":
            k = next(k for k, v in CONCEPTS.items() if v[1] in text)
            name = re.match(r"What was (.+)'s " + re.escape(CONCEPTS[k][1]), text)[1]
            if not self.search(name, SHORT[k]):
                self.note = "This company is not in the collection.\n"
            else:
                self.note = f"The passages do not show the {SHORT[k]} for {ends[0][:4]}. I will search once more.\n"
                self.search(name, f"{STATEMENT[k]} {SHORT[k]} {ends[0][:4]}")
                self.note = "The report does not give this figure.\n"
            return self.steps + [self.note + "ANSWER: NOT AVAILABLE"]
        ratio = next((v for v in RATIOS.values() if v[2] in text), None)
        if q["type"] in ("ratio", "compare"):
            a, b, _, u = ratio; res = []
            for c in acc:
                e = ends[0] if ends else self.lib.meta[c]["year_end"]
                g = self.read(c, [(a, e), (b, e)])
                if g is None: return None
                x, y = g[a, e][0], g[b, e][0]
                res.append(self.calc(f"{x} / {y}" + (" * 100" if u == "%" else "")))
            if q["type"] == "ratio": return self.steps + [f"ANSWER: {fmt(res[0])}"]
            n = [self.lib.meta[c]["name"] for c in acc]; best = n[0] if float(res[0]) > float(res[1]) else n[1]
            return self.steps + [f"{n[0]}: {fmt(res[0])}. {n[1]}: {fmt(res[1])}. The question asks for the company with the higher value.\nANSWER: {best}"]
        k = max((k for k, v in CONCEPTS.items() if v[1] in text), key=lambda k: len(CONCEPTS[k][1]))
        g = self.read(acc[0], [(k, e) for e in ends])
        if g is None: return None
        if q["type"] == "change":
            v = self.calc(f"({g[k, ends[1]][0]} / {g[k, ends[0]][0]} - 1) * 100")
            return self.steps + [f"ANSWER: {fmt(v)}"]
        x, scale = g[k, ends[0]]
        if scale == 1e6: return self.steps + [f"{self.note}ANSWER: {x}"]
        v = self.calc({1: f"{x} / 1000000", 1e3: f"{x} / 1000", 1e9: f"{x} * 1000"}[scale])
        return self.steps + [f"ANSWER: {float(v):.10g}"]


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    qs = json.load(open(tools.DATA / f"questions_{split}.json"))[: int(sys.argv[2]) if len(sys.argv) > 2 else None]
    accs = set(json.load(open(tools.DATA / "splits.json"))[split])
    lib = tools.Library(accs)
    facts = {d["accession"]: annual(d)[1] for d in map(json.loads, open(tools.DATA / "corpus.jsonl")) if d["accession"] in accs}
    T, keep, why = Teacher(lib, facts, random.Random(5)), [], collections.Counter()
    for q in qs:
        steps = T.play(q)
        if steps is None: why[q["type"], "figure not found by search"] += 1; continue
        if len(steps) > 8: why[q["type"], "too many steps"] += 1; continue
        it = iter(steps)
        rec = solve([q], lambda batch: [next(it)], lib)[0]
        m = mark(q, rec["output"])
        if m != "correct" or next(it, None) is not None: why[q["type"], "replay " + m] += 1; continue
        why[q["type"], "kept"] += 1
        keep.append({"id": q["id"], "type": q["type"], "messages": rec["messages"]})
    for k, v in sorted(why.items()): print(*k, v)
    with open(tools.DATA / f"training_{split}.jsonl", "w") as f:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("kept", len(keep), "of", len(qs))


if __name__ == "__main__":
    main()
