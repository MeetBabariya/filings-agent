"""Build questions with answers that can be checked by a program, split by company."""
import collections, datetime as dt, json, pathlib, random, re
from concepts import CONCEPTS, RATIOS, shows

DATA = pathlib.Path(__file__).parents[1] / "data"
SPLIT = {"train": 140, "val": 25, "test": 45}
PER_TYPE = {"train": 500, "val": 30, "test": 60}
D = dt.date.fromisoformat
nice = lambda d: f"{D(d):%B} {D(d).day}, {D(d).year}"


def clean_name(n):
    n = re.sub(r"\s+", " ", n.replace("\xa0", " ")).strip()
    n = re.sub(r"\s*/[A-Z]{2,3}/?$", "", n)
    return " ".join(w.capitalize() if w.strip(",.").isalpha() and w.isupper() and len(w.strip(",.")) > 4 else w for w in n.split())


def annual(doc):
    """Figures per concept and year end, kept only if a matching table row in the report prints them."""
    rows = [l for l in doc["text"].split("\n") if l.startswith("|")]
    end = max(f["end"] for f in doc["facts"]["Assets"])
    out, why = {}, collections.Counter()
    for key, (tags, _, label, kind) in CONCEPTS.items():
        per_tag = []
        for t in tags:
            vals = collections.defaultdict(set)
            for f in doc["facts"].get(t, []):
                days = (D(f["end"]) - D(f["start"])).days if f["start"] else None
                if (kind == "stock" and days is None) or (kind == "flow" and days and 350 <= days <= 380):
                    vals[f["end"]].add(f["val"])
            if end in vals:
                per_tag.append(vals)
        if not per_tag:
            why["not reported"] += 1; continue
        if len(per_tag) > 1 and per_tag[0][end] != per_tag[1][end]:
            why["two tags disagree"] += 1; continue
        named = [r for r in rows if re.search(label, r.split("|")[1].strip(), re.I)]
        for e, v in per_tag[0].items():
            v = next(iter(v)) if len(v) == 1 else None
            if not v or abs(v) < 1e5:
                why["zero, tiny or restated twice"] += 1; continue
            ev = next((r for r in named if shows(r, v)), None)
            if ev is None:
                why["not printed in the report"] += 1; continue
            out.setdefault(key, {})[e] = (v, ev)
            why["kept"] += 1
    return end, out, why


def main():
    rng = random.Random(11)
    docs = [json.loads(l) for l in open(DATA / "corpus.jsonl")]
    stats, info = collections.Counter(), []
    for d in docs:
        end, A, why = annual(d); stats += why
        info.append({"cik": d["cik"], "accession": d["accession"], "name": clean_name(d["name"]), "end": end, "A": A, "low": d["text"].lower()})
    print(dict(stats))
    rng.shuffle(info)
    used = {d["cik"] for d in docs}
    frames = json.load(open(DATA / "frames.json"))["NetIncomeLoss"]
    outside = sorted({clean_name(v["entityName"]) for k, v in frames.items() if int(k) not in used and abs(v["val"]) > 2e8})
    start, out_docs = 0, {}
    for split, n in SPLIT.items():
        C = info[start:start + n]; start += n
        pools = collections.defaultdict(list)

        def add(kind, q, answer, unit, cs, needs):
            pools[kind].append({"type": kind, "question": q, "answer": answer, "unit": unit, "companies": [c["accession"] for c in cs],
                                "evidence": [c["A"][k][e][1] for c, k, e in needs]})
        for c in C:
            A, nm, end = c["A"], c["name"], c["end"]
            prior = {k: max((e for e in v if e < end and (D(end) - D(e)).days < 380), default=None) for k, v in A.items()}
            when = lambda k, e: ("for the fiscal year ended " if CONCEPTS[k][3] == "flow" else "as of ") + nice(e)
            for k, v in A.items():
                for e in v:
                    if (D(end) - D(e)).days > 1100: continue
                    q = rng.choice(["What was {n}'s {w} {t}, in millions of US dollars?", "In millions of US dollars, how much was {n}'s {w} {t}?",
                                    "Find {n}'s {w} {t}. Give the answer in millions of US dollars."])
                    add("lookup", q.format(n=nm, w=CONCEPTS[k][1], t=when(k, e)), v[e][0] / 1e6, "usd_m", [c], [(c, k, e)])
                p = prior[k]
                if end in v and p and v[p][0] > 0 and v[end][0] > 0 and 0.2 < v[end][0] / v[p][0] < 5:
                    q = rng.choice(["By what percentage did {n}'s {w} change from {a} to {b}?", "What was the percentage change in {n}'s {w} between {a} and {b}?"])
                    s = "the fiscal year ended " if CONCEPTS[k][3] == "flow" else ""
                    add("change", q.format(n=nm, w=CONCEPTS[k][1], a=s + nice(p), b=s + nice(end)), (v[end][0] / v[p][0] - 1) * 100, "%", [c], [(c, k, p), (c, k, end)])
            for r, (a, b, w, u) in RATIOS.items():
                for e in A.get(a, {}):
                    if e in A.get(b, {}) and (D(end) - D(e)).days < 380 and A[b][e][0] > 0:
                        x = A[a][e][0] / A[b][e][0] * (100 if u == "%" else 1)
                        t = ("for the fiscal year ended " if CONCEPTS[a][3] == "flow" else "as of ") + nice(e)
                        add("ratio", f"What was {nm}'s {w} {t}?", x, u, [c], [(c, a, e), (c, b, e)])
            for k in ("rnd", "goodwill", "inventory", "dividends", "buybacks"):
                word = {"rnd": "research and development", "goodwill": "goodwill", "inventory": "inventor", "dividends": "dividend", "buybacks": "repurchase"}[k]
                if k not in A and word not in c["low"]:
                    add("missing", f"What was {nm}'s {CONCEPTS[k][1]} {when(k, end)}, in millions of US dollars?", None, "none", [c], [])
            old = str(D(end).year - rng.choice([8, 9, 10])) + end[4:]
            old = old.replace("02-29", "02-28")
            k = rng.choice([k for k in ("revenue", "net_income", "assets", "cash") if k in A] or ["assets"])
            add("missing", f"What was {nm}'s {CONCEPTS[k][1]} {when(k, old)}, in millions of US dollars?", None, "none", [c], [])
        for _ in range(len(C)):
            k = rng.choice(["revenue", "net_income", "assets"]); n2 = outside.pop(rng.randrange(len(outside)))
            add("missing", f"What was {n2}'s {CONCEPTS[k][1]} {when(k, '2025-12-31')}, in millions of US dollars?", None, "none", [], [])
        for _ in range(PER_TYPE[split] * 8):
            a, b = rng.sample(C, 2); r = rng.choice(list(RATIOS)); x, y, w, u = RATIOS[r]
            if a["end"] != b["end"] or any(a["end"] not in c["A"].get(k, {}) for c in (a, b) for k in (x, y)): continue
            va, vb = (c["A"][x][c["end"]][0] / c["A"][y][c["end"]][0] * (100 if u == "%" else 1) for c in (a, b))
            if min(c["A"][y][c["end"]][0] for c in (a, b)) <= 0 or abs(va - vb) < (1 if u == "%" else 0.1): continue
            add("compare", f"Which company had the higher {w} in its latest annual report, {a['name']} or {b['name']}?", (a if va > vb else b)["name"], "name", [a, b],
                [(c, k, c["end"]) for c in (a, b) for k in (x, y)])
            pools["compare"][-1]["options"] = [a["name"], b["name"]]
        qs = []
        for kind, pool in sorted(pools.items()):
            seen = {}
            for q in pool: seen.setdefault(q["question"], q)
            pool = list(seen.values()); rng.shuffle(pool)
            # take turns between companies so that no single company dominates
            by = collections.defaultdict(list)
            for q in pool: by[tuple(q["companies"][:1])].append(q)
            take = []
            while len(take) < PER_TYPE[split] and any(by.values()):
                for v in by.values():
                    if v and len(take) < PER_TYPE[split]: take.append(v.pop())
            qs += take
        rng.shuffle(qs)
        for i, q in enumerate(qs): q["id"] = f"{split}-{i:04d}"
        json.dump(qs, open(DATA / f"questions_{split}.json", "w"), indent=1)
        out_docs[split] = [c["accession"] for c in C]
        print(split, len(C), "companies", dict(collections.Counter(q["type"] for q in qs)))
    json.dump(out_docs, open(DATA / "splits.json", "w"))
    json.dump({c["accession"]: {"name": c["name"], "year_end": c["end"]} for c in info}, open(DATA / "companies.json", "w"), indent=1)


if __name__ == "__main__":
    main()
