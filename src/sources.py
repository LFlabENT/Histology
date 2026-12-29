from pathlib import Path
import re, requests, concurrent.futures as cf, subprocess, os, sys, json, time, hashlib

D = Path("data")
R = D / "raw"
M = D / "metadata"
G = R / "geo"


def task(spec):
    key, url, n = spec
    p = Path(key)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + ".part")
    if p.exists() and p.stat().st_size > 0 and (not n or p.stat().st_size == n):
        return
    code = subprocess.call(
        [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "20",
            "--retry",
            "2",
            "--speed-limit",
            "1024",
            "--speed-time",
            "70",
            "--max-time",
            "1200",
            "-C",
            "-",
            "-o",
            str(q),
            url,
        ]
    )
    if code or not q.exists() or (n and n != q.stat().st_size):
        print("FAIL", p, url[:135])
        return
    q.replace(p)
    print("OK", p, p.stat().st_size, flush=True)


def files():
    for sid in ["181300", "208253", "300147", "103322"]:
        pre = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE{sid[:3]}nnn/GSE{sid}/suppl/"
        if sid in ("181300", "208253", "103322"):
            fname = (
                f"GSE{sid}_RAW.tar"
                if sid != "103322"
                else "GSE103322_HNSCC_all_data.txt.gz"
            )
            yield G / fname, pre + fname, None
        if sid != "103322":
            for s in re.findall(
                "!Series_sample_id = (GSM[0-9]+)", (M / f"GSE{sid}.txt").read_text()
            ):
                yield (
                    M / f"{s}.txt",
                    f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={s}&targ=self&form=text&view=full",
                    None,
                )
    yield (
        R / "clinical/cbio_patient.json",
        "https://www.cbioportal.org/api/studies/hnsc_tcga_pan_can_atlas_2018/clinical-data?clinicalDataType=PATIENT&projection=DETAILED&pageSize=100000",
        None,
    )
    yield (
        M / "41467_2023_40271_MOESM1_ESM.pdf",
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC10439131.1/41467_2023_40271_MOESM1_ESM.pdf",
        None,
    )
    yield (
        R / "clinical/survival.tsv",
        "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp",
        None,
    )
    yield (
        R / "clinical/cdr.xlsx",
        "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
        None,
    )
    for line in (M / "GSE300147.files").read_text().splitlines()[2:]:
        name, sz = line.split("\t")[1], int(line.split("\t")[3])
        if (
            not name.endswith(
                (
                    "cells.parquet.gz",
                    "cell_feature_matrix.h5",
                    ".tif.gz",
                    "alignment.csv.gz",
                )
            )
            or "morphology" in name
        ):
            continue
        a = name.split("_")[0]
        yield (
            G / "xenium" / name,
            f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9054nnn/{a}/suppl/{name}",
            sz,
        )


def gdcm():
    for project in ["TCGA-HNSC", "CPTAC-HNSCC", "CPTAC-3"]:
        cond = [
            ("cases.project.project_id", [project]),
            ("data_type", ["Slide Image"]),
            ("access", ["open"]),
        ]
        if project == "CPTAC-3":
            cond.append(
                (
                    "cases.primary_site",
                    [
                        "Other and ill-defined sites in lip, oral cavity and pharynx",
                        "Larynx",
                        "Tonsil",
                        "Tongue, NOS",
                        "Floor of mouth",
                        "Oropharynx",
                        "Other and unspecified parts of tongue",
                    ],
                )
            )
        r = requests.get(
            "https://api.gdc.cancer.gov/files",
            params=dict(
                filters=json.dumps(
                    {
                        "op": "and",
                        "content": [
                            {"op": "in", "content": {"field": k, "value": v}}
                            for k, v in cond
                        ],
                    }
                ),
                fields="file_id,file_name,file_size,md5sum,cases.submitter_id,cases.primary_site,cases.disease_type,cases.case_id",
                size=5000,
            ),
            timeout=60,
        )
        print("GDC", project, r.status_code, len(r.content), r.text[:70])
        if r.ok:
            (M / (project + ".json")).write_bytes(r.content)


if __name__ == "__main__":
    specs = list(files())
    (M / "sources.json").write_text(
        json.dumps([[str(p), u, n] for p, u, n in specs], indent=2)
    )
    with cf.ThreadPoolExecutor(7) as pool:
        job = pool.submit(gdcm) if not (M / "TCGA-HNSC.json").exists() else None
        list(pool.map(task, specs))
        if job:
            job.result()
        missing = [
            str(p)
            for p, url, n in specs
            if not p.exists() or p.stat().st_size == 0 or (n and p.stat().st_size != n)
        ]
        if missing:
            raise RuntimeError(missing)
