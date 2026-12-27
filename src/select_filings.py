"""Pick 10-K reports filed in 2026 and match them to SEC's structured figures.

Report text: alea-institute/kl3m-data-edgar-10-k (CC BY 4.0). Figures: SEC XBRL frames API.
Both carry the SEC accession number, so a question and its report can never be mismatched.
"""
import concurrent.futures as cf, json, pathlib, time
import pyarrow.compute as pc, pyarrow.parquet as pq, requests
from huggingface_hub import HfFileSystem

DATA = pathlib.Path(__file__).parents[1] / "data"
BASE = "datasets/alea-institute/kl3m-data-edgar-10-k/data/"
UA = {"User-Agent": "filings-research-script/1.0"}
META = ["accession", "form", "filing_date", "ciks", "document_type", "n_tokens"]
START = "2026-01-15"


def scan(path):
    out = []
    with HfFileSystem().open(path, "rb", block_size=2**20) as h:
        f = pq.ParquetFile(h)
        names = [f.metadata.row_group(0).column(c).path_in_schema for c in range(f.metadata.num_columns)]
        i = names.index("filing_date")
        for g in range(f.metadata.num_row_groups):
            if str(f.metadata.row_group(g).column(i).statistics.max) < START:
                continue
            t = f.read_row_group(g, columns=META)
            for r in t.filter(pc.equal(t["document_type"], "10-K")).to_pylist():
                if r["form"] == "10-K" and str(r["filing_date"]) >= START:
                    out.append({**r, "filing_date": str(r["filing_date"]), "cik": int(r["ciks"][0]), "file": path, "rg": g})
    return out


def frame(tag, period):
    r = requests.get(f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/{period}.json", headers=UA, timeout=60)
    time.sleep(0.2)
    return {d["cik"]: d for d in r.json()["data"]} if r.ok else {}


if __name__ == "__main__":
    files = [f"{BASE}train-{i:05d}-of-00092.parquet" for i in range(92)]
    with cf.ThreadPoolExecutor(12) as ex:
        rows = [r for rs in ex.map(scan, files) for r in rs]
    json.dump(rows, open(DATA / "filings_meta.json", "w"))
    print(len(rows), "10-K main documents;", len({(r["file"], r["rg"]) for r in rows}), "row groups;",
          min(r["filing_date"] for r in rows), "to", max(r["filing_date"] for r in rows))
    fr = {}
    for tag, p in [("Revenues", "CY2025"), ("RevenueFromContractWithCustomerExcludingAssessedTax", "CY2025"), ("NetIncomeLoss", "CY2025"),
                   ("OperatingIncomeLoss", "CY2025"), ("Assets", "CY2025Q4I"), ("AssetsCurrent", "CY2025Q4I"),
                   ("LiabilitiesCurrent", "CY2025Q4I"), ("StockholdersEquity", "CY2025Q4I")]:
        fr[tag] = frame(tag, p); print(tag, len(fr[tag]))
    json.dump(fr, open(DATA / "frames.json", "w"))
