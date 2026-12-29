"""Retrieve source inventories before starting large downloads."""

import json
from pathlib import Path
import requests


def download(name, url, marker):
    dest = Path("data/metadata") / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.is_file() and marker in dest.read_text():
        return
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    if marker not in r.text:
        raise ValueError(f"Unexpected catalogue from {url}")
    dest.write_bytes(r.content)


if __name__ == "__main__":
    for sid in ("181300", "208253", "300147"):
        download(
            f"GSE{sid}.txt",
            f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE{sid}&targ=self&form=text&view=full",
            "!Series_sample_id",
        )
    download(
        "GSE300147.files",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE300nnn/GSE300147/suppl/filelist.txt",
        "GSM9054471",
    )
