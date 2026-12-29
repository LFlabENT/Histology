import requests, json
from pathlib import Path

p = Path("data/raw/clinical/tcga_cases.json")
if not p.exists():
    r = requests.get(
        "https://api.gdc.cancer.gov/cases",
        params=dict(
            filters=json.dumps(
                {
                    "op": "in",
                    "content": {"field": "project.project_id", "value": ["TCGA-HNSC"]},
                }
            ),
            fields="submitter_id,primary_site,exposures.pack_years_smoked,exposures.tobacco_smoking_status,exposures.cigarettes_per_day,exposures.years_smoked,diagnoses.tissue_or_organ_of_origin,diagnoses.ajcc_pathologic_stage,diagnoses.treatments.treatment_type,diagnoses.treatments.treatment_or_therapy,diagnoses.treatments.days_to_treatment_start",
            size=1000,
        ),
        timeout=70,
    )
    r.raise_for_status()
    p.write_bytes(r.content)
a = json.loads(p.read_text())["data"]["hits"]
print(len(a), list(a[0].keys()), a[0].get("exposures", [None])[0])
