"""The two tools the agent may use: search one company's annual report, and a calculator."""
import ast, difflib, json, math, operator, pathlib, re
from rank_bm25 import BM25Okapi

DATA = pathlib.Path(__file__).parents[1] / "data"
MAX = 2400  # characters per passage
TABLE, MAIN, B = 2.0, 2.0, 0.5  # search weights, tuned on the training companies only
STATEMENT = re.compile(r"consolidated\s+(statements?\s+of|balance\s+sheets?|results)|(statements?\s+of\s+(consolidated|operations|income|earnings|cash))|balance\s+sheets?", re.I)
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}
STOP = set("the of a an and in for to was what s is as by on its from at with which how much millions us dollars".split())


def words(t):
    stem = lambda w: w[:-3] + "y" if len(w) > 5 and w.endswith("ies") else w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w
    return [stem(w) for w in re.findall(r"[a-z]+|\d{4}", t.lower().replace("\u200b", "")) if w not in STOP]


def tidy(line):
    """Drop the empty cells that filing tables use for spacing."""
    if not line.startswith("|"):
        return line.replace("\u200b", "").strip()
    c = [x.replace("\u200b", "").strip() for x in line.strip().strip("|").split("|")]
    if all(set(x) <= set("-: ") for x in c):
        return ""
    return "| " + " | ".join([c[0]] + [x for x in c[1:] if x]) + " |"


def passages(text):
    """Split a report into passages. A table keeps the lines above it (title, units) and repeats its header if cut."""
    out, prose, table = [], [], []

    def flush_prose():
        nonlocal prose
        t = "\n".join(prose)
        while t:
            cut = len(t) if len(t) <= MAX else max(t.rfind("\n", 0, MAX), MAX // 2)
            out.append(t[:cut].strip()); t = t[cut:].strip()
        prose = []

    def flush_table():
        nonlocal table, prose
        lead = "\n".join(prose[-6:])[-500:]
        flush_prose()
        head, body = table[:2], table[2:]
        cur = [lead, *head]
        for r in body:
            if sum(map(len, cur)) + len(r) > MAX and len(cur) > 3:
                out.append("\n".join(cur).strip()); cur = [lead, *head]
            cur.append(r)
        out.append("\n".join(cur).strip()); table = []
    for raw in text.split("\n"):
        l = tidy(raw)
        if not l or l == "---":
            continue
        if l.startswith("|"):
            table.append(l)
        else:
            if table:
                flush_table()
            prose.append(l)
    if table:
        flush_table()
    flush_prose()
    return [p for p in out if len(p) > 40]


def boost(p):
    lead, _, table = p.partition("\n|")
    rows = table.count("\n|")
    title = lead[-200:] + "\n" + "\n".join(table.split("\n")[:2])  # some reports print the title inside the table
    return (TABLE if rows >= 2 else 1) * (MAIN if rows >= 10 and STATEMENT.search(title) else 1)


class Library:
    def __init__(self, accessions=None):
        self.meta = json.load(open(DATA / "companies.json"))
        self.docs, self.index = {}, {}
        for l in open(DATA / "corpus.jsonl"):
            d = json.loads(l)
            if accessions is None or d["accession"] in accessions:
                self.docs[d["accession"]] = passages(d["text"])
        self.names = {self.meta[a]["name"].lower(): a for a in self.docs}

    def find(self, company):
        key = lambda n: re.sub(r"\b(inc|corp|corporation|co|company|ltd|limited|plc|the|holdings?|group)\b|[^a-z0-9 ]", "", n.lower()).split()
        q = key(company)
        for n, a in self.names.items():
            if key(n) == q:
                return a
        m = difflib.get_close_matches(" ".join(q), [" ".join(key(n)) for n in self.names], 1, 0.85)
        return next((a for n, a in self.names.items() if m and " ".join(key(n)) == m[0]), None)

    def search(self, company, query, k=3):
        a = self.find(company)
        if a is None:
            return None, []
        if a not in self.index:
            self.index[a] = BM25Okapi([words(p) for p in self.docs[a]], b=B)
        s = self.index[a].get_scores(words(query))
        # figures live in tables, so a passage with a table is preferred
        s = [x * boost(p) for x, p in zip(s, self.docs[a])]
        top = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return a, [self.docs[a][i] for i in top]

    def search_report(self, company, query):
        a, ps = self.search(company, query)
        if a is None:
            return f"No annual report for '{company}' in this collection."
        m = self.meta[a]
        return f"{m['name']}, annual report for the year ended {m['year_end']}\n\n" + "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(ps))


def calculator(expression):
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.operand))
        raise ValueError
    try:
        x = str(expression).replace("$", "").replace("%", "")
        x = re.sub(r"(?<=\d),(?=\d{3})", "", x)
        v = ev(ast.parse(x[:300], mode="eval"))
        return f"{v:.6g}" if math.isfinite(v) else "Error: not a finite number"
    except Exception:
        return "Error: use only numbers and + - * / ( )"
