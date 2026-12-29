"""Command line entry point for the study."""

from pathlib import Path
import argparse, os, subprocess, sys

ROOT = Path(__file__).resolve().parent
FETCH, TRAIN, FIGURES = (
    "inventory sources bulk gdc_clin idc ext_clin slideio",
    "spatial register targets clinical encode fit geometry validate apply run_transfer",
    "figures clinical_figures",
)
NEEDED = ["tcga_linked.csv", "slide_geometry.csv.gz"]
INDEX_ANALYSES = (
    "reliability requirement error_structure xenium_cells xenium_sensitivity "
    "specificity_maps specificity_survival supp_tables"
)
PAPER_FIGURES = "mainfigs clinfigs edfigs"


def run(stages, folder=ROOT / "src"):
    for entry in stages.split():
        name, *args = entry.split(":")
        print("Running", name, *args, flush=True)
        subprocess.run(
            [sys.executable, str(folder / (name + ".py")), *args],
            cwd=ROOT,
            check=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=[
            "fetch",
            "train",
            "sensitivity",
            "figures",
            "validate-index",
            "paper-figures",
            "verify",
        ],
    )
    p.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results/tables",
        help="Study tables for the sensitivity analysis",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/sensitivity",
        help="Destination for aggregate statistics",
    )
    opt = p.parse_args()
    if opt.command in ("validate-index", "paper-figures"):
        stages = INDEX_ANALYSES if opt.command == "validate-index" else PAPER_FIGURES
        run(stages, ROOT / "analysis")
        return
    if opt.command == "verify":
        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT,
            check=True,
        )
        return
    if opt.command == "sensitivity":
        missing = [n for n in NEEDED if not (opt.input / n).is_file()]
        if missing:
            p.error(
                "Missing input files in " + str(opt.input) + ": " + ", ".join(missing)
            )
        sys.path.insert(0, str(ROOT / "src"))
        from sensitivity import analyse

        analyse(opt.input.resolve(), opt.output.resolve())
        return
    for folder in (
        "data/raw",
        "data/metadata",
        "data/processed",
        "checkpoints",
        "logs",
        "results/figures",
        "results/tables",
        "results/sensitivity",
        "data/raw/geo/xenium",
        "data/raw/clinical",
        "data/raw/tcga",
        "data/raw/external",
        "data/raw/slide",
    ):
        (ROOT / folder).mkdir(exist_ok=True, parents=True)
    if opt.command == "fetch":
        os.environ["GDC_CURL"] = "1"
        run(FETCH)
    if opt.command == "train":
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not dev or "," in dev or dev == "-1":
            p.error("Select exactly one available CUDA device before training.")
        run(TRAIN)
        run("sensitivity")
    if opt.command == "figures":
        run(FIGURES + " artwork")


if __name__ == "__main__":
    main()
