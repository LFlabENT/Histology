import json, requests, csv
from pathlib import Path

P = Path("data/metadata/cptac_index.csv")
who = sorted(set(x["PatientID"] for x in csv.DictReader(P.open())))
url = "https://api.gdc.cancer.gov/cases"
r = requests.get(
    url,
    params={
        "filters": json.dumps(
            {"op": "in", "content": {"field": "submitter_id", "value": who}}
        ),
        "expand": "project,demographic,diagnoses,exposures,follow_ups",
        "size": 500,
    },
    timeout=90,
)
print(r.status_code, len(r.content))
r.raise_for_status()
a = r.json()["data"]["hits"]
print(len(a))
p = Path("data/raw/clinical/cptac_cases.json")
p.write_bytes(r.content)
if len(a):
    from collections import Counter

    print(Counter(x["project"]["project_id"] for x in a))
    print(Counter(x["demographic"].get("vital_status") for x in a))
    print(
        Counter(
            x.get("diagnoses", [{}])[0].get("days_to_last_follow_up") is not None
            for x in a
        )
    )
