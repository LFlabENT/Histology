"""Wait for every expected slide, then lock transferred output and run patient-level analyses."""

from pathlib import Path
import json, os, sys, time, subprocess, csv

P = Path("data/processed")
D = Path("data/raw")
M = Path("data/metadata")


def ready():
    a = json.loads((M / "TCGA-HNSC.json").read_text())["data"]["hits"]
    tc = [
        i["id"]
        for i in a
        if "-DX" in i["file_name"] and i["file_name"].lower().endswith(".svs")
    ]
    ex = [
        r["PatientID"] + "_" + r["crdc_series_uuid"]
        for r in csv.DictReader((M / "cptac_index.csv").open())
        if r["SeriesDescription"] == "HE tumor"
    ]
    assert len(tc) == 472 and len(ex) == 111
    missing = [[], [], []]
    for k in tc + ex:
        for i, path in enumerate(
            [
                D / ("external" if k.startswith("C3") else "slide") / (k + ".json"),
                P / "features" / (k + ".npz"),
                P / "maps" / (k + ".npz"),
            ]
        ):
            if not path.is_file():
                missing[i].append(k)
    return missing


if __name__ == "__main__":
    prev = None
    while True:
        mis = ready()
        now = list(map(len, mis))
        if now != prev:
            print(
                time.strftime("%T"),
                "remaining slides, embeddings, maps",
                now,
                flush=True,
            )
        if not any(mis):
            break
        if "--wait" not in sys.argv:
            raise RuntimeError("Pending studies")
        prev = now
        time.sleep(45)
    for flag in ["stop_dino", "stop_maps"]:
        Path("logs", flag).touch()
    for script, arg in [
        ("apply.py", ["--collect"]),
        ("outcomes.py", []),
        ("acquisition.py", []),
        ("clinical_figures.py", []),
    ]:
        print(time.strftime("%T"), script, flush=True)
        with open("logs/final_" + script[:-3] + ".log", "w") as log:
            subprocess.run(
                [sys.executable, "src/" + script, *arg],
                stdout=log,
                stderr=log,
                check=True,
            )
    print("Transfer analysis complete.", flush=True)
