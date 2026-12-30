"""100 hand-written questions in everyday wording about the validation companies. No template from training is used.
Every answer is calculated here from the SEC figures, and every figure must be reachable with the agent's own search tool."""
import collections, json, random, re, sys
import tools
from make_questions import annual
from make_training import Teacher

lib = tools.Library()
val = set(json.load(open(tools.DATA / "splits.json"))["val"])
DOC = {d["accession"]: d for d in map(json.loads, open(tools.DATA / "corpus.jsonl")) if d["accession"] in val}
FACT = {a: annual(d)[1] for a, d in DOC.items()}
needs = []
EITHER = {"loss": "usd_m", "drop_usd": "usd_m", "drop": "%"}


def f(company, key, year=2025):
    a = lib.find(company); assert a in val, company
    e = [e for e in FACT[a][key] if e[:4] == str(year)]; assert len(e) == 1, (company, key, year, e)
    needs.append((a, key, e[0]))
    return FACT[a][key][e[0]][0] / 1e6


grow = lambda c, k, a=2024, b=2025: (f(c, k, b) / f(c, k, a) - 1) * 100
pct = lambda c, a, b, y=2025: f(c, a, y) / f(c, b, y) * 100
FS, LVS, ROL, PC, MLI, CIG, ICE, AON, WTW = "First Solar", "Las Vegas Sands", "Rollins", "PC Connection", "Mueller Industries", "Cigna", "Intercontinental Exchange", "Aon", "Willis Towers Watson"
CAD, SEN, SHEN, NOB, SEA, MAY, SOL, CCH, ISG = "Cadre Holdings", "Sensient Technologies", "Shenandoah Telecommunications", "Noble Corporation", "Seadrill", "Mayville Engineering", "Solaris Energy Infrastructure", "Cross Country Healthcare", "Information Services Group"
NIN, ZUR, CWA, WAB, CBRE = "Nine Energy Service", "Zurn Elkay Water Solutions", "Clearwater Analytics", "Westinghouse Air Brake Technologies", "CBRE"
top = lambda key, *cs: max(cs, key=lambda c: f(c, key))
low = lambda key, *cs: min(cs, key=lambda c: f(c, key))
year = lambda c, key, fn=max: str(fn((2023, 2024, 2025), key=lambda y: f(c, key, y)))
Q = [
 # one figure, everyday wording
 ("figure", f"How much cash and cash equivalents was {FS} sitting on when it closed out 2025?", "usd_m", lambda: f(FS, "cash")),
 ("figure", f"What did {ROL} bring in from customers over the whole of 2025?", "usd_m", lambda: f(ROL, "revenue")),
 ("figure", f"How much did {PC} hand back to shareholders as dividends last year (2025)?", "usd_m", lambda: f(PC, "dividends")),
 ("figure", f"I need the size of {AON}'s balance sheet at the end of 2025, meaning everything it owns.", "usd_m", lambda: f(AON, "assets")),
 ("figure", f"How much stock did {CAD} have in its warehouses at year-end 2025, going by the balance sheet?", "usd_m", lambda: f(CAD, "inventory")),
 ("figure", f"What was the bottom line at {SEN} in 2025?", "usd_m", lambda: f(SEN, "net_income")),
 ("figure", f"How much cash did the day-to-day business of {NOB} generate in 2025?", "usd_m", lambda: f(NOB, "cfo")),
 ("figure", f"How big was {MAY}'s loss for 2025?", "loss", lambda: f(MAY, "net_income")),
 ("figure", f"What was {MLI}'s tax bill in its 2025 income statement?", "usd_m", lambda: f(MLI, "tax")),
 ("figure", f"What did {LVS} spend on buying back its own shares in 2025?", "usd_m", lambda: f(LVS, "buybacks")),
 ("figure", f"How much did {LVS} put into building and upgrading its resorts, i.e. capital expenditures, in 2025?", "usd_m", lambda: f(LVS, "capex")),
 ("figure", f"How much did engineers and scientists cost {FS} in 2025? I mean the R&D line.", "usd_m", lambda: f(FS, "rnd")),
 ("figure", f"What bills does {ZUR} have to settle within a year, as of the end of 2025?", "usd_m", lambda: f(ZUR, "current_liabilities")),
 ("figure", f"How much goodwill is {AON} carrying from past acquisitions at the end of 2025?", "usd_m", lambda: f(AON, "goodwill")),
 ("figure", f"What were {CCH}'s sales two years before 2025?", "usd_m", lambda: f(CCH, "revenue", 2023)),
 ("figure", f"Before interest and taxes, what did {WTW}'s operations earn in 2025?", "usd_m", lambda: f(WTW, "operating_income")),
 ("figure", f"What did {SEN} pay its shareholders in dividends during 2024?", "usd_m", lambda: f(SEN, "dividends", 2024)),
 ("figure", f"What were all of {ZUR}'s assets worth on the books when 2024 ended?", "usd_m", lambda: f(ZUR, "assets", 2024)),
 # growth
 ("growth", f"How fast did {FS}'s sales grow in 2025?", "%", lambda: grow(FS, "revenue")),
 ("growth", f"{CCH}'s sales shrank in 2025. By how many percent?", "drop", lambda: grow(CCH, "revenue")),
 ("growth", f"How much bigger, in percent, was {ROL}'s profit in 2025 than in 2023?", "%", lambda: grow(ROL, "net_income", 2023)),
 ("growth", f"By what percent did {PC} raise its total dividend payments in 2025?", "%", lambda: grow(PC, "dividends")),
 ("growth", f"Did {SOL} pile on assets in 2025? Tell me the percentage increase.", "%", lambda: grow(SOL, "assets")),
 ("growth", f"{SEN}'s inventories went up during 2025. What is that in percent?", "%", lambda: grow(SEN, "inventory")),
 ("growth", f"How much more did {LVS} take in during 2025 compared with 2023, in percent?", "%", lambda: grow(LVS, "revenue", 2023)),
 ("growth", f"By how many percent did {NOB}'s cash pile grow over 2025?", "%", lambda: grow(NOB, "cash")),
 ("growth", f"Year over year, how did {MLI}'s operating profit develop in 2025, in percent?", "%", lambda: grow(MLI, "operating_income")),
 ("growth", f"How much did overhead costs (SG&A) at {CAD} rise in 2025, in percent?", "%", lambda: grow(CAD, "sga")),
 ("growth", f"{FS} cut back on capital spending in 2025. How large was the cut in percent?", "drop", lambda: grow(FS, "capex")),
 ("growth", f"What was the percentage jump in {CWA}'s goodwill during 2025?", "%", lambda: grow(CWA, "goodwill")),
 ("growth", f"How strongly did {ISG}'s net income rise in 2025, in percent?", "%", lambda: grow(ISG, "net_income")),
 ("growth", f"By how many percent did {ZUR} increase its net income in 2025?", "%", lambda: grow(ZUR, "net_income")),
 # calculations that training never showed
 ("new calculation", f"What was {FS}'s free cash flow in 2025? Take operating cash flow minus capital expenditures.", "usd_m", lambda: f(FS, "cfo") - f(FS, "capex")),
 ("new calculation", f"Did {SHEN} burn cash in 2025? Work out operating cash flow less capital expenditures.", "usd_m", lambda: f(SHEN, "cfo") - f(SHEN, "capex")),
 ("new calculation", f"How much did {ZUR} return to its owners in 2025, counting both dividends and share buybacks?", "usd_m", lambda: f(ZUR, "dividends") + f(ZUR, "buybacks")),
 ("new calculation", f"Add up what {PC} spent on dividends and buybacks in 2025.", "usd_m", lambda: f(PC, "dividends") + f(PC, "buybacks")),
 ("new calculation", f"What share of its 2025 profit did {ROL} pay out as dividends?", "%", lambda: pct(ROL, "dividends", "net_income")),
 ("new calculation", f"How many percent of {SEN}'s 2025 earnings went to dividends?", "%", lambda: pct(SEN, "dividends", "net_income")),
 ("new calculation", f"What was {MLI}'s working capital at the end of 2025, so current assets minus current liabilities?", "usd_m", lambda: f(MLI, "current_assets") - f(MLI, "current_liabilities")),
 ("new calculation", f"How much would {CAD} have left over at year-end 2025 if it used its current assets to pay all current liabilities?", "usd_m", lambda: f(CAD, "current_assets") - f(CAD, "current_liabilities")),
 ("new calculation", f"For every 100 dollars of sales in 2025, how many dollars did {PC} spend on SG&A?", "%", lambda: pct(PC, "sga", "revenue")),
 ("new calculation", f"How much of {ROL}'s 2025 revenue was eaten up by selling, general and administrative costs, in percent?", "%", lambda: pct(ROL, "sga", "revenue")),
 ("new calculation", f"What portion of {FS}'s total assets was held in cash and cash equivalents at the end of 2025, in percent?", "%", lambda: pct(FS, "cash", "assets")),
 ("new calculation", f"How many percent of everything {SEN} owned at the end of 2025 was inventory?", "%", lambda: pct(SEN, "inventory", "assets")),
 ("new calculation", f"{SOL} invested heavily in 2025. How many times its operating cash flow did it spend on property, plant and equipment?", "x", lambda: f(SOL, "capex") / f(SOL, "cfo")),
 ("new calculation", f"How much revenue did {ROL} make in 2025 for each dollar of assets it had at year-end?", "x", lambda: f(ROL, "revenue") / f(ROL, "assets")),
 ("new calculation", f"What percentage of sales did {LVS} plough back into capital expenditures in 2025?", "%", lambda: pct(LVS, "capex", "revenue")),
 ("new calculation", f"How many times over did {NOB}'s 2025 operating cash flow cover its dividends?", "x", lambda: f(NOB, "cfo") / f(NOB, "dividends")),
 ("new calculation", f"If you add 2023, 2024 and 2025 together, how much profit did {FS} make?", "usd_m", lambda: sum(f(FS, "net_income", y) for y in (2023, 2024, 2025))),
 ("new calculation", f"On average, how much operating cash flow did {ROL} generate per year from 2023 to 2025?", "usd_m", lambda: sum(f(ROL, "cfo", y) for y in (2023, 2024, 2025)) / 3),
 ("new calculation", f"After paying for property, plant and equipment, how much of its 2025 operating cash flow did {CAD} have left?", "usd_m", lambda: f(CAD, "cfo") - f(CAD, "capex")),
 # differences in dollars
 ("difference", f"How many more dollars did {FS} sell in 2025 than in 2024?", "usd_m", lambda: f(FS, "revenue") - f(FS, "revenue", 2024)),
 ("difference", f"By how much did {CIG}'s share buybacks fall in 2025, in dollars?", "drop_usd", lambda: f(CIG, "buybacks") - f(CIG, "buybacks", 2024)),
 ("difference", f"How much cash and cash equivalents did {MLI} add during 2025?", "usd_m", lambda: f(MLI, "cash") - f(MLI, "cash", 2024)),
 ("difference", f"In dollars, how much lower were {CCH}'s total assets at the end of 2025 than a year earlier?", "drop_usd", lambda: f(CCH, "assets") - f(CCH, "assets", 2024)),
 ("difference", f"How much more did {LVS} earn from operations in 2025 than in 2023, in dollars?", "usd_m", lambda: f(LVS, "operating_income") - f(LVS, "operating_income", 2023)),
 ("difference", f"{SEA} went from a profit in 2024 to a loss in 2025. How big was the swing in dollars?", "drop_usd", lambda: f(SEA, "net_income") - f(SEA, "net_income", 2024)),
 ("difference", f"What did {AON} add in goodwill during 2025, in dollars?", "usd_m", lambda: f(AON, "goodwill") - f(AON, "goodwill", 2024)),
 ("difference", f"How many extra dollars went into inventory at {PC} between the end of 2024 and the end of 2025?", "usd_m", lambda: f(PC, "inventory") - f(PC, "inventory", 2024)),
 ("difference", f"{CWA} spent more on R&D in 2025. How much more, in dollars?", "usd_m", lambda: f(CWA, "rnd") - f(CWA, "rnd", 2024)),
 ("difference", f"By how many dollars did {AON}'s cash from operations improve in 2025?", "usd_m", lambda: f(AON, "cfo") - f(AON, "cfo", 2024)),
 ("difference", f"How much more in dividends did {MLI} pay in 2025 than two years before?", "usd_m", lambda: f(MLI, "dividends") - f(MLI, "dividends", 2023)),
 ("difference", f"How far did {MAY}'s sales drop in 2025, in dollars?", "drop_usd", lambda: f(MAY, "revenue") - f(MAY, "revenue", 2024)),
 ("difference", f"{NIN} lost more in 2025 than in 2024. How much more, in dollars?", "drop_usd", lambda: f(NIN, "net_income") - f(NIN, "net_income", 2024)),
 # companies against each other
 ("companies", f"Who sold more in 2025, {ROL} or {MLI}?", "name", lambda: top("revenue", ROL, MLI)),
 ("companies", f"Which one had the bigger pile of cash and cash equivalents at the end of 2025: {FS}, {LVS} or {AON}?", "name", lambda: top("cash", FS, LVS, AON)),
 ("companies", f"{SEN}, {CAD} or {ZUR}: whose 2025 profit was the largest?", "name", lambda: top("net_income", SEN, CAD, ZUR)),
 ("companies", f"Between {AON} and {WTW}, who carries more goodwill at the end of 2025?", "name", lambda: top("goodwill", AON, WTW)),
 ("companies", f"Which company paid out less in dividends in 2025, {ROL} or {NOB}?", "name", lambda: low("dividends", ROL, NOB)),
 ("companies", f"Who grew sales faster in 2025, {FS} or {SOL}?", "name", lambda: max((FS, SOL), key=lambda c: grow(c, "revenue"))),
 ("companies", f"Whose sales grew faster in 2025, {ROL}'s or {SEN}'s?", "name", lambda: max((ROL, SEN), key=lambda c: grow(c, "revenue"))),
 ("companies", f"Which business generated more operating cash in 2025: {WTW}, {AON} or {ICE}?", "name", lambda: top("cfo", WTW, AON, ICE)),
 ("companies", f"Of {NIN}, {MAY} and {CCH}, which one lost the most money in 2025?", "name", lambda: low("net_income", NIN, MAY, CCH)),
 ("companies", f"Which has the smaller balance sheet at the end of 2025, {CAD} or {MAY}?", "name", lambda: low("assets", CAD, MAY)),
 ("companies", f"Who spent more on R&D in 2025, {FS} or {CWA}?", "name", lambda: top("rnd", FS, CWA)),
 ("companies", f"Which one keeps a larger part of sales as operating profit in 2025, {MLI} or {FS}?", "name", lambda: max((MLI, FS), key=lambda c: pct(c, "operating_income", "revenue"))),
 ("companies", f"Which company put more money into share buybacks in 2025, {CBRE} or {ICE}?", "name", lambda: top("buybacks", CBRE, ICE)),
 ("companies", f"Who had more inventory at the end of 2025, {FS} or {SEN}?", "name", lambda: top("inventory", FS, SEN)),
 # which year
 ("year", f"In which year did {SEN} generate the most operating cash: 2023, 2024 or 2025?", "year", lambda: year(SEN, "cfo")),
 ("year", f"When was {CCH}'s revenue highest: 2023, 2024 or 2025?", "year", lambda: year(CCH, "revenue")),
 ("year", f"{FS}'s capital expenditures peaked in one of the years 2023, 2024 and 2025. Which one?", "year", lambda: year(FS, "capex")),
 ("year", f"Which of the years 2023, 2024 and 2025 was the least profitable for {CIG}, by net income for shareholders?", "year", lambda: year(CIG, "net_income", min)),
 ("year", f"In which year did {PC} make its highest net income: 2023, 2024 or 2025?", "year", lambda: year(PC, "net_income")),
 ("year", f"Looking at 2023, 2024 and 2025, when did {CAD} generate the least operating cash?", "year", lambda: year(CAD, "cfo", min)),
 ("year", f"When did {MAY} earn the most from operations: 2023, 2024 or 2025?", "year", lambda: year(MAY, "operating_income")),
 ("year", f"Of 2023, 2024 and 2025, which year saw the largest share buybacks at {CIG}?", "year", lambda: year(CIG, "buybacks")),
 ("year", f"Which year was best for {NOB} in terms of net income: 2023, 2024 or 2025?", "year", lambda: year(NOB, "net_income")),
 ("year", f"In which of the years 2023, 2024 and 2025 did {WAB} generate the most cash from operations?", "year", lambda: year(WAB, "cfo")),
 # nothing to find
 ("not available", f"What was {ROL}'s revenue back in 2012?", "none", None),
 ("not available", "How much profit did Netflix make in 2025?", "none", None),
 ("not available", "What were Starbucks' sales in 2025?", "none", None),
 ("not available", f"How much cash did {FS} have at the end of 2011?", "none", None),
 ("not available", "Can you tell me how much Nike spent on dividends in its latest year?", "none", None),
 ("not available", f"What will {ROL}'s revenue be in 2031?", "none", None),
 ("not available", f"How much did {LVS} earn from its casino in Tokyo in 2025?", "none", None),
 ("not available", f"What was {CAD}'s total debt back in 2008?", "none", None),
 ("not available", f"How much inventory did {CWA} hold at the end of 2025?", "none", None),
 ("not available", f"What was {SEN}'s net income in 2009?", "none", None),
 ("not available", "Which had the higher revenue in 2025, Tesla or Ford? Give me the revenue of the winner.", "none", None),
 ("not available", f"How much did {MLI} make in sales during 2014?", "none", None),
]


def main():
    out, teacher, unreachable = [], Teacher(lib, FACT, random.Random(5)), []
    for i, (kind, text, unit, fn) in enumerate(Q):
        needs.clear(); y = fn() if fn else None; n = list(dict.fromkeys(needs))
        r = {"id": f"hard-{i:03d}", "type": kind, "question": text, "answer": y, "unit": unit,
             "companies": list(dict.fromkeys(a for a, _, _ in n)), "evidence": [f"{k} {e}: {FACT[a][k][e][1]}" for a, k, e in n]}
        if unit in EITHER:
            r["unit"], r["either_sign"] = EITHER[unit], True  # "how much did it fall" may be answered with or without a minus
        if unit == "year":
            r["options"] = ["2023", "2024", "2025"]
        if unit == "name":
            r["options"] = [c for c in sorted({v for v in globals().values() if isinstance(v, str) and len(v) > 2}, key=text.find) if c in text]
            assert y in r["options"] and len(r["options"]) in (2, 3), r
        for a in r["companies"]:  # the normal search words must be able to find every figure
            teacher.steps, teacher.note = [], ""
            if teacher.read(a, [(k, e) for b, k, e in n if b == a]) is None: unreachable.append((r["id"], text))
        out.append(r)
    assert len(out) == 100 and not unreachable
    assert len({r["question"] for r in out}) == len(out)
    old = {q["question"] for s in ("train", "val", "test") for q in json.load(open(tools.DATA / f"questions_{s}.json"))}
    assert not old & {r["question"] for r in out}
    json.dump(out, open(tools.DATA / "questions_hard.json", "w"), indent=1, ensure_ascii=False)
    print(len(out), collections.Counter(r["type"] for r in out)); print("not reachable", unreachable)
    for r in out: print(r["id"], "|", r["question"], "|", r["answer"] if not isinstance(r["answer"], float) else round(r["answer"], 3), "|", " ## ".join(r["evidence"])[:330])
    print("outside companies in the collection:", [c for c in ("Netflix", "Starbucks", "Nike", "Tesla", "Ford", "Ford Motor") if lib.find(c)])
    for c, w in [(CAD, "2008"), (LVS, "tokyo|japan"), (CWA, "inventor"), (ROL, "2012"), (ROL, "2031"), (FS, "2011"), (SEN, "2009"), (MLI, "2014")]:
        t = DOC[lib.find(c)]["text"]; print(c, w, [t[max(0, m.start() - 50):m.end() + 60].replace("\n", " ") for m in re.finditer(w, t, re.I)][:4])


if __name__ == "__main__":
    main()
