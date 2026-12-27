"""Choose companies, download their report text and their figures as filed in that same report."""
import collections, concurrent.futures as cf, json, pathlib, random, threading, time
import pyarrow.parquet as pq, requests
from huggingface_hub import HfFileSystem, hf_hub_download
from tokenizers import Tokenizer

DATA = pathlib.Path(__file__).parents[1] / "data"
UA = {"User-Agent": "filings-research-script/1.0", "Accept-Encoding": "gzip"}
N_GROUPS, N_COMPANIES = 18, 210
_lock, _next = threading.Lock(), [0.0]


def sec(url):
    """At most 6 requests a second, under SEC's published limit of 10."""
    with _lock:
        wait = _next[0] - time.time()
        _next[0] = max(time.time(), _next[0]) + 1 / 6
    if wait > 0:
        time.sleep(wait)
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    return r.json()


def choose():
    rows, fr = json.load(open(DATA / "filings_meta.json")), json.load(open(DATA / "frames.json"))
    good = []
    for r in rows:
        c = str(r["cik"])
        rev = fr["Revenues"].get(c) or fr["RevenueFromContractWithCustomerExcludingAssessedTax"].get(c)
        if not rev or rev["val"] < 1e8 or fr["NetIncomeLoss"].get(c, {}).get("accn") != r["accession"]:
            continue
        if not all(c in fr[t] for t in ("OperatingIncomeLoss", "Assets", "AssetsCurrent", "LiabilitiesCurrent", "StockholdersEquity")):
            continue
        if 40_000 < r["n_tokens"] < 200_000:
            good.append({**r, "name": rev["entityName"]})
    rng = random.Random(7)
    groups = collections.defaultdict(list)
    for r in good:
        groups[r["file"], r["rg"]].append(r)
    print(len(good), "usable companies in", len(groups), "row groups")
    keys = [k for k in sorted(groups) if len(groups[k]) >= 8]
    picked = [r for k in rng.sample(keys, min(N_GROUPS, len(keys))) for r in groups[k]]
    rng.shuffle(picked)
    return picked[:N_COMPANIES]


def facts(r):
    d = sec(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{r['cik']:010d}.json")
    out = {}
    for tag, v in d["facts"].get("us-gaap", {}).items():
        x = [{k: f.get(k) for k in ("start", "end", "val")} for f in v["units"].get("USD", []) if f["accn"] == r["accession"]]
        if x:
            out[tag] = x
    return r["accession"], {"name": d["entityName"], "facts": out}


def text(job):
    (path, g), want = job
    with HfFileSystem().open(path, "rb", block_size=2**22) as h:
        t = pq.ParquetFile(h).read_row_group(g, columns=["accession", "document_type", "tokens"]).to_pylist()
    return {r["accession"]: r["tokens"] for r in t if r["document_type"] == "10-K" and r["accession"] in want}


if __name__ == "__main__":
    t0 = time.time()
    picked = choose()
    jobs = collections.defaultdict(set)
    for r in picked:
        jobs[r["file"], r["rg"]].add(r["accession"])
    tok = Tokenizer.from_file(hf_hub_download("alea-institute/kl3m-004-128k-cased", "tokenizer.json")).compile()
    with cf.ThreadPoolExecutor(6) as a, cf.ThreadPoolExecutor(4) as b:
        F, T = a.map(facts, picked), b.map(text, jobs.items())
        F, tokens = dict(F), {k: v for d in T for k, v in d.items()}
    print("downloaded", len(F), "figure sets,", len(tokens), "reports", round(time.time() - t0), "s")
    with open(DATA / "corpus.jsonl", "w") as f:
        for r in picked:
            a = r["accession"]
            if a in tokens:
                f.write(json.dumps({"accession": a, "cik": r["cik"], "name": F[a]["name"], "filed": r["filing_date"],
                                    "facts": F[a]["facts"], "text": tok.decode(tokens[a], skip_special_tokens=True)}) + "\n")
    print("done", round(time.time() - t0), "s")
