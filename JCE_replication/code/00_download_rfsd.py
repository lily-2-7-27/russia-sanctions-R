"""Download the Russian Financial Statements Database (RFSD), 2014-2025, from Hugging Face.

Source: Bondarkov, Ledenev and Skougarevskiy (2025), dataset `irlspbru/RFSD`, one parquet file per year
(~0.5 GB each, ~6.2 GB in total). Files are saved to data/rfsd/RFSD/year=YYYY/part-0.parquet
(or to $RFSD_DIR). Interrupted downloads resume.
"""
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

URL = "https://huggingface.co/datasets/irlspbru/RFSD/resolve/main/RFSD/year%3D{y}/part-0.parquet"
YEARS = range(2014, 2026)

for y in YEARS:
    dest = C.RFSD_DIR / f"year={y}" / "part-0.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(URL.format(y=y), allow_redirects=True, timeout=60)
    total = int(head.headers.get("content-length", 0))
    have = dest.stat().st_size if dest.exists() else 0
    if total and have == total:
        print(f"{y}: already complete ({total / 1e6:.0f} MB)")
        continue
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(URL.format(y=y), headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "ab" if have else "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    print(f"{y}: done ({dest.stat().st_size / 1e6:.0f} MB)")
