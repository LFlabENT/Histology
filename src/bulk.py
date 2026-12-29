from pathlib import Path
import json, time, hashlib, requests, concurrent.futures as cf

M = Path("data/metadata")
R = Path("data/raw/tcga")
R.mkdir(exist_ok=True)


def get(f):
    p = R / (f["id"] + ".tsv")
    for i in range(5):
        try:
            if p.exists() and hashlib.md5(p.read_bytes()).hexdigest() == f["md5sum"]:
                return
            b = requests.get(
                "https://api.gdc.cancer.gov/data/" + f["id"], timeout=100
            ).content
            if hashlib.md5(b).hexdigest() == f["md5sum"]:
                p.write_bytes(b)
                print("OK", p, flush=True)
                return
        except Exception as e:
            print(str(e)[:100], flush=True)
        time.sleep(3 * (i + 1))
    print("FAIL", f["id"], flush=True)


if __name__ == "__main__":
    p = M / "bulk.json"
    if not p.exists():
        c = [
            ("cases.project.project_id", ["TCGA-HNSC"]),
            ("data_type", ["Gene Expression Quantification"]),
            ("analysis.workflow_type", ["STAR - Counts"]),
            ("access", ["open"]),
            ("cases.samples.sample_type", ["Primary Tumor"]),
        ]
        r = requests.get(
            "https://api.gdc.cancer.gov/files",
            params=dict(
                filters=json.dumps(
                    {
                        "op": "and",
                        "content": [
                            {"op": "in", "content": {"field": k, "value": v}}
                            for k, v in c
                        ],
                    }
                ),
                fields="file_id,file_name,file_size,md5sum,cases.submitter_id,cases.primary_site,cases.samples.submitter_id,cases.samples.sample_type",
                size=5000,
            ),
            timeout=60,
        )
        r.raise_for_status()
        p.write_bytes(r.content)
    a = json.loads(p.read_text())["data"]["hits"]
    print("records", len(a), flush=True)
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(get, a))
