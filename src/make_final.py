"""100 hand-written questions in everyday wording about the 45 test companies, for the one final test.
Written before any model saw these companies, with the same mix of question types as the 100 development questions.
Every answer is calculated here from the SEC figures, and every figure must be reachable with the agent's own search tool."""
import collections, difflib, json, random, re
import tools
from make_questions import annual
from make_training import Teacher

lib = tools.Library()
test = set(json.load(open(tools.DATA / "splits.json"))["test"])
DOC = {d["accession"]: d for d in map(json.loads, open(tools.DATA / "corpus.jsonl")) if d["accession"] in test}
FACT = {a: annual(d)[1] for a, d in DOC.items()}
needs = []
EITHER = {"loss": "usd_m", "drop_usd": "usd_m", "drop": "%"}


def f(company, key, year=2025):
    a = lib.find(company); assert a in test, company
    e = [e for e in FACT[a][key] if e[:4] == str(year)]; assert len(e) == 1, (company, key, year, e)
    needs.append((a, key, e[0]))
    return FACT[a][key][e[0]][0] / 1e6


grow = lambda c, k, a=2024, b=2025: (f(c, k, b) / f(c, k, a) - 1) * 100
pct = lambda c, a, b, y=2025: f(c, a, y) / f(c, b, y) * 100
diff = lambda c, k, a=2024, b=2025: f(c, k, b) - f(c, k, a)
three = lambda c, k: [f(c, k, y) for y in (2023, 2024, 2025)]
top = lambda key, *cs: max(cs, key=lambda c: f(c, key))
low = lambda key, *cs: min(cs, key=lambda c: f(c, key))
year = lambda c, key, fn=max: str(fn((2023, 2024, 2025), key=lambda y: f(c, key, y)))
VER, AVI, PRI, ALL, OSC, AGC, QUA, CVR, ERI, TER = "Vericel", "Avista", "Primo Brands", "Allison Transmission", "Oscar Health", "AGCO", "Quaker Chemical", "CVR Energy", "Erie Indemnity", "Teradata"
DOU, ORL, MOH, PER, BOW, SCI, HAC, MAR, CHR, NCS = "Douglas Dynamics", "O'Reilly Automotive", "Mohawk Industries", "Perrigo", "Bowman Consulting", "Service Corporation International", "Hackett Group", "MarketWise", "C.H. Robinson Worldwide", "NCS Multistage"
FIR, WEX, AKA, COM, GRA, JET, PAR, TOO, TEN, WHI = "FirstEnergy", "WEX", "a.k.a. Brands", "Compass", "GrafTech International", "JetBlue Airways", "Parsons", "Tootsie Roll Industries", "Tenable", "Whirlpool"
AXC, ZEB, HUB, ATL, CVS, REP, PMI, WIL, TNC, MKS = "Axcelis Technologies", "Zebra Technologies", "Hubbell", "Atlas Energy Solutions", "CVS Health", "Republic Services", "Philip Morris International", "Williams Companies", "Tennant", "MKS"
HAR, TEG = "Harmony Biosciences", "Tegna"
Q = [
 ("figure", f"What revenue did {VER} book in 2025?", "usd_m", lambda: f(VER, "revenue")),
 ("figure", f"After everything was paid, what profit was left for {ALL} in 2025?", "usd_m", lambda: f(ALL, "net_income")),
 ("figure", f"How deep in the red was {JET} in 2025? Give the net loss.", "loss", lambda: f(JET, "net_income")),
 ("figure", f"What does {ORL} have lying in its stores and distribution centers in inventory at the end of 2025?", "usd_m", lambda: f(ORL, "inventory")),
 ("figure", f"What did {PMI} transfer to its shareholders as dividends in 2025?", "usd_m", lambda: f(PMI, "dividends")),
 ("figure", f"How much money did {TEN} put into research and development in 2025?", "usd_m", lambda: f(TEN, "rnd")),
 ("figure", f"{HAR}: how much cash and cash equivalents were in the bank when 2025 ended?", "usd_m", lambda: f(HAR, "cash")),
 ("figure", f"Which amount did {WIL} spend on property, plant and equipment during 2025?", "usd_m", lambda: f(WIL, "capex")),
 ("figure", f"What did the income tax line at {HUB} come to for 2025?", "usd_m", lambda: f(HUB, "tax")),
 ("figure", f"How much operating profit did {CVS} make in 2024?", "usd_m", lambda: f(CVS, "operating_income", 2024)),
 ("figure", f"Going back to 2023, what were {WHI}'s net sales?", "usd_m", lambda: f(WHI, "revenue", 2023)),
 ("figure", f"What was {ZEB}'s goodwill worth in the books at the end of 2025?", "usd_m", lambda: f(ZEB, "goodwill")),
 ("figure", f"How much cash came in from running the business at {REP} in 2025?", "usd_m", lambda: f(REP, "cfo")),
 ("figure", f"What part of its own stock did {WEX} buy back in 2025, in dollars spent?", "usd_m", lambda: f(WEX, "buybacks")),
 ("figure", f"If you add up all the assets of {FIR} at the end of 2025, what do you get?", "usd_m", lambda: f(FIR, "assets")),
 ("figure", f"How much did {TNC} spend on selling and administration (S&A) in 2025?", "usd_m", lambda: f(TNC, "sga")),
 ("figure", f"What does {MOH} owe within the next twelve months, going by total current liabilities at the end of 2025?", "usd_m", lambda: f(MOH, "current_liabilities")),
 ("figure", f"How large was the shareholders' equity of {AXC} at the end of 2024?", "usd_m", lambda: f(AXC, "equity", 2024)),
 # growth
 ("growth", f"By how many percent did {COM}'s revenue climb in 2025?", "%", lambda: grow(COM, "revenue")),
 ("growth", f"{WHI} sold less in 2025 than the year before. What was the decline in percent?", "drop", lambda: grow(WHI, "revenue")),
 ("growth", f"In percent, how much did {CHR}'s net income gain in 2025?", "%", lambda: grow(CHR, "net_income")),
 ("growth", f"{HAR} spent more on R&D in 2025 than in 2024. What is the increase in percent?", "%", lambda: grow(HAR, "rnd")),
 ("growth", f"What percentage did {ALL}'s cash and cash equivalents gain between the end of 2024 and the end of 2025?", "%", lambda: grow(ALL, "cash")),
 ("growth", f"How many percent more did {SCI} pay in dividends in 2025 than in 2023?", "%", lambda: grow(SCI, "dividends", 2023)),
 ("growth", f"{TEG}'s net income fell sharply in 2025. By what percentage?", "drop", lambda: grow(TEG, "net_income")),
 ("growth", f"In percentage terms, how much did inventories build up at {ORL} during 2025?", "%", lambda: grow(ORL, "inventory")),
 ("growth", f"How much higher was {PMI}'s operating income in 2025 than two years earlier, in percent?", "%", lambda: grow(PMI, "operating_income", 2023)),
 ("growth", f"{ATL} slashed its capital spending in 2025. By how many percent?", "drop", lambda: grow(ATL, "capex")),
 ("growth", f"What was the percentage rise in {ERI}'s revenue in 2025?", "%", lambda: grow(ERI, "revenue")),
 ("growth", f"By what percentage did operating cash flow at {FIR} go up in 2025?", "%", lambda: grow(FIR, "cfo")),
 ("growth", f"How strongly did {BOW}'s total assets expand in 2025, in percent?", "%", lambda: grow(BOW, "assets")),
 ("growth", f"{TER} trimmed its SG&A in 2025. How many percent lower was it than in 2024?", "drop", lambda: grow(TER, "sga")),
 # calculations
 ("new calculation", f"How much free cash flow did {REP} have in 2025, i.e. cash from operating activities less purchases of property and equipment?", "usd_m", lambda: f(REP, "cfo") - f(REP, "capex")),
 ("new calculation", f"How many dollars was {AVI}'s 2025 operating cash flow short of its capital expenditures?", "drop_usd", lambda: f(AVI, "cfo") - f(AVI, "capex")),
 ("new calculation", f"What did {PRI}'s shareholders receive in 2025 when dividends and repurchased shares are taken together?", "usd_m", lambda: f(PRI, "dividends") + f(PRI, "buybacks")),
 ("new calculation", f"{TNC} paid dividends and bought back shares in 2025. What did both cost in total?", "usd_m", lambda: f(TNC, "dividends") + f(TNC, "buybacks")),
 ("new calculation", f"Out of every 100 dollars {ERI} earned in net income in 2025, how many were paid as dividends?", "%", lambda: pct(ERI, "dividends", "net_income")),
 ("new calculation", f"Which part of its 2025 net income did {TOO} hand out in cash dividends, in percent?", "%", lambda: pct(TOO, "dividends", "net_income")),
 ("new calculation", f"Take {DOU}'s current assets at the end of 2025 and deduct its current liabilities. What remains?", "usd_m", lambda: f(DOU, "current_assets") - f(DOU, "current_liabilities")),
 ("new calculation", f"How much working capital did {AXC} have at the end of 2025?", "usd_m", lambda: f(AXC, "current_assets") - f(AXC, "current_liabilities")),
 ("new calculation", f"What percentage of {VER}'s 2025 revenue went into selling, general and administrative expenses?", "%", lambda: pct(VER, "sga", "revenue")),
 ("new calculation", f"How heavy was SG&A at {HUB} in 2025, measured as a percentage of sales?", "%", lambda: pct(HUB, "sga", "revenue")),
 ("new calculation", f"How many percent of {HAR}'s total assets were cash and cash equivalents at the end of 2025?", "%", lambda: pct(HAR, "cash", "assets")),
 ("new calculation", f"At the end of 2025, what share of {DOU}'s total assets sat in inventories, in percent?", "%", lambda: pct(DOU, "inventory", "assets")),
 ("new calculation", f"For each dollar of operating cash flow in 2025, how many dollars did {WIL} put into capital expenditures?", "x", lambda: f(WIL, "capex") / f(WIL, "cfo")),
 ("new calculation", f"How many dollars of revenue did {PAR} generate in 2025 per dollar of total assets at year-end?", "x", lambda: f(PAR, "revenue") / f(PAR, "assets")),
 ("new calculation", f"What percentage of {MKS}'s 2025 revenue was spent on capital expenditures?", "%", lambda: pct(MKS, "capex", "revenue")),
 ("new calculation", f"How often could {REP} have paid its 2025 dividends out of its 2025 operating cash flow?", "x", lambda: f(REP, "cfo") / f(REP, "dividends")),
 ("new calculation", f"What did {JET} lose in total over 2023, 2024 and 2025? Add the three net losses.", "loss", lambda: sum(three(JET, "net_income"))),
 ("new calculation", f"What was {HUB}'s average yearly net income over 2023, 2024 and 2025?", "usd_m", lambda: sum(three(HUB, "net_income")) / 3),
 ("new calculation", f"How much of {ERI}'s 2025 operating cash flow was still there after paying the dividends?", "usd_m", lambda: f(ERI, "cfo") - f(ERI, "dividends")),
 # differences in dollars
 ("difference", f"How many dollars more did {CVS} take in during 2025 than during 2024?", "usd_m", lambda: diff(CVS, "revenue")),
 ("difference", f"{WHI} had less cash and cash equivalents at the end of 2025 than a year before. How much less, in dollars?", "drop_usd", lambda: diff(WHI, "cash")),
 ("difference", f"By how many dollars did {ZEB}'s goodwill go up during 2025?", "usd_m", lambda: diff(ZEB, "goodwill")),
 ("difference", f"What is the dollar gap between {PMI}'s net income in 2025 and in 2024?", "usd_m", lambda: diff(PMI, "net_income")),
 ("difference", f"How many dollars did {SCI} add to its share repurchases in 2025 compared with 2024?", "usd_m", lambda: diff(SCI, "buybacks")),
 ("difference", f"{CHR} reached a higher operating income in 2025. How many dollars more than in 2023 was it?", "usd_m", lambda: diff(CHR, "operating_income", 2023)),
 ("difference", f"In dollars, by how much did {CVR}'s operating cash flow shrink in 2025?", "drop_usd", lambda: diff(CVR, "cfo")),
 ("difference", f"How many dollars did {TEN} spend on R&D in 2025 beyond what it spent in 2024?", "usd_m", lambda: diff(TEN, "rnd")),
 ("difference", f"{PER}'s total assets got smaller during 2025. How many dollars were lost?", "drop_usd", lambda: diff(PER, "assets")),
 ("difference", f"{AGC} went from a net loss in 2024 to a net profit in 2025. How many dollars lie between the two?", "usd_m", lambda: diff(AGC, "net_income")),
 ("difference", f"How many dollars of extra dividends did {WIL} pay in 2025 compared to 2023?", "usd_m", lambda: diff(WIL, "dividends", 2023)),
 ("difference", f"How far apart, in dollars, are {AXC}'s sales in 2025 and 2024?", "drop_usd", lambda: diff(AXC, "revenue")),
 ("difference", f"By how many dollars did the inventories of {QUA} rise in 2025?", "usd_m", lambda: diff(QUA, "inventory")),
 # companies against each other
 ("companies", f"Which had more revenue in 2025, {HUB} or {ZEB}?", "name", lambda: top("revenue", HUB, ZEB)),
 ("companies", f"{TER}, {TEN} or {AXC}: which one invested the most in R&D in 2025?", "name", lambda: top("rnd", TER, TEN, AXC)),
 ("companies", f"Who earned a higher net income in 2025, {REP} or {ORL}?", "name", lambda: top("net_income", REP, ORL)),
 ("companies", f"Whose goodwill is larger at the end of 2025, {CVS}'s or {PMI}'s?", "name", lambda: top("goodwill", CVS, PMI)),
 ("companies", f"Of {FIR} and {AVI}, who distributed less money as dividends in 2025?", "name", lambda: low("dividends", FIR, AVI)),
 ("companies", f"Who had the stronger revenue growth in 2025, {VER} or {COM}?", "name", lambda: max((VER, COM), key=lambda c: grow(c, "revenue"))),
 ("companies", f"In 2025, did {ZEB} or {HUB} increase its sales by the larger percentage?", "name", lambda: max((ZEB, HUB), key=lambda c: grow(c, "revenue"))),
 ("companies", f"Among {WIL}, {REP} and {FIR}, who brought in the most cash from operations in 2025?", "name", lambda: top("cfo", WIL, REP, FIR)),
 ("companies", f"Who made the biggest net loss in 2025: {JET}, {PER} or {GRA}?", "name", lambda: low("net_income", JET, PER, GRA)),
 ("companies", f"Who has fewer total assets at the end of 2025, {DOU} or {AXC}?", "name", lambda: low("assets", DOU, AXC)),
 ("companies", f"Did {SCI} or {WEX} spend more on repurchasing shares in 2025?", "name", lambda: top("buybacks", SCI, WEX)),
 ("companies", f"Which one turns more of its sales into operating profit in 2025, in percent of revenue: {HUB} or {ALL}?", "name", lambda: max((HUB, ALL), key=lambda c: pct(c, "operating_income", "revenue"))),
 ("companies", f"Who paid more income tax expense in 2025, {MOH} or {CHR}?", "name", lambda: top("tax", MOH, CHR)),
 ("companies", f"Who is sitting on more inventory at the end of 2025, {WHI} or {AGC}?", "name", lambda: top("inventory", WHI, AGC)),
 # which year
 ("year", f"2023, 2024 or 2025: in which of them did {TEG} have the most revenue?", "year", lambda: year(TEG, "revenue")),
 ("year", f"When did {CHR} make the largest net income: 2023, 2024 or 2025?", "year", lambda: year(CHR, "net_income")),
 ("year", f"Of the three years 2023 to 2025, which was {MOH}'s best by cash from operations?", "year", lambda: year(MOH, "cfo")),
 ("year", f"In what year did {ATL} have the highest operating income: 2023, 2024 or 2025?", "year", lambda: year(ATL, "operating_income")),
 ("year", f"Which year was the weakest for {WIL}'s operating income: 2023, 2024 or 2025?", "year", lambda: year(WIL, "operating_income", min)),
 ("year", f"{ORL} bought back shares in 2023, 2024 and 2025. In which year did it spend the most on that?", "year", lambda: year(ORL, "buybacks")),
 ("year", f"When did {DOU} bring in the most cash from operations: 2023, 2024 or 2025?", "year", lambda: year(DOU, "cfo")),
 ("year", f"Looking at 2023 to 2025, in which year did {JET} lose the most money?", "year", lambda: year(JET, "net_income", min)),
 ("year", f"In which year was {TNC}'s net income the lowest: 2023, 2024 or 2025?", "year", lambda: year(TNC, "net_income", min)),
 ("year", f"Which of 2023, 2024 and 2025 saw the highest net income at {TOO}?", "year", lambda: year(TOO, "net_income")),
 # nothing to find
 ("not available", f"What did {HUB} earn in net income in 2010?", "none", None),
 ("not available", "How much revenue did Adobe make in 2025?", "none", None),
 ("not available", "What was Pfizer's net income in 2025?", "none", None),
 ("not available", f"How much cash and cash equivalents did {TEN} hold at the end of 2013?", "none", None),
 ("not available", "How much did Intel spend on R&D in its latest fiscal year?", "none", None),
 ("not available", f"How much will {ZEB} sell in 2030?", "none", None),
 ("not available", f"What revenue did {ORL} make with its stores in Japan in 2025?", "none", None),
 ("not available", f"How much did {CVS} pay in dividends in 2009?", "none", None),
 ("not available", f"How much inventory did {ERI} have at the end of 2025?", "none", None),
 ("not available", f"What were {WHI}'s total assets in 2011?", "none", None),
 ("not available", "Who had more sales in 2025, Boeing or Airbus? Tell me the sales of the larger one.", "none", None),
 ("not available", f"What did {REP} spend on research and development in 2025?", "none", None),
]


def main():
    out, teacher, unreachable = [], Teacher(lib, FACT, random.Random(5)), []
    names = [v for k, v in globals().items() if isinstance(v, str) and k.isupper() and len(k) == 3]
    for i, (kind, text, unit, fn) in enumerate(Q):
        needs.clear(); y = fn() if fn else None; n = list(dict.fromkeys(needs))
        r = {"id": f"final-{i:03d}", "type": kind, "question": text, "answer": y, "unit": unit,
             "companies": list(dict.fromkeys(a for a, _, _ in n)), "evidence": [f"{k} {e}: {FACT[a][k][e][1]}" for a, k, e in n]}
        if unit in EITHER: r["unit"], r["either_sign"] = EITHER[unit], True
        if unit == "year": r["options"] = ["2023", "2024", "2025"]
        if unit == "name":
            r["options"] = [c for c in sorted(names, key=text.find) if c in text]
            assert y in r["options"] and len(r["options"]) in (2, 3), r
        for a in r["companies"]:
            teacher.steps, teacher.note = [], ""
            if teacher.read(a, [(k, e) for b, k, e in n if b == a]) is None: unreachable.append((r["id"], text))
        out.append(r)
    print(len(out), collections.Counter(r["type"] for r in out)); print("not reachable:", *unreachable, sep="\n  ")
    for r in out: print(r["id"], "|", r["question"], "|", round(r["answer"], 3) if isinstance(r["answer"], float) else r["answer"], "|", " ## ".join(e[:120] for e in r["evidence"]))
    strip = lambda q: re.sub(r"\d{4}", "Y", re.sub("|".join(map(re.escape, sorted(names, key=len, reverse=True))), "N", q)).lower()
    seen = {q["question"] for s in ("train", "val", "test", "hard") for q in json.load(open(tools.DATA / f"questions_{s}.json"))}
    seen |= {m["messages"][1]["content"] for m in map(json.loads, open(tools.DATA / "training_natural.jsonl"))}
    assert not seen & {r["question"] for r in out} and len({r["question"] for r in out}) == 100
    print("outside companies in the collection:", [c for c in ("Adobe", "Pfizer", "Intel", "Boeing", "Airbus") if lib.find(c)])
    for c, w in [(HUB, "2010"), (TEN, "2013"), (ZEB, "2030"), (ORL, "japan"), (CVS, "2009"), (ERI, "inventor"), (WHI, "2011"), (REP, "research and dev")]:
        t = DOC[lib.find(c)]["text"]; print(c, w, [t[max(0, m.start() - 50):m.end() + 60].replace("\n", " ") for m in re.finditer(w, t, re.I)][:4])
    if not unreachable: json.dump(out, open(tools.DATA / "questions_final.json", "w"), indent=1, ensure_ascii=False); print("written")


if __name__ == "__main__":
    main()
