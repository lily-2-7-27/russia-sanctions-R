"""Download the KSE Institute #LeaveRussia company lists (public pages of https://leave-russia.org).

The paper uses a snapshot taken on 5 December 2026 (4,338 companies). The database is updated
continuously, so a new download can differ slightly from that snapshot. Pages are saved to
data/kse/raw/ (or $KSE_RAW) and parsed by 01_parse_kse.py.
"""
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

HEAD = {"User-Agent": "Mozilla/5.0 (academic research replication)"}
for page in ["companies-that-exited", "leaving-companies", "staying-companies"]:
    html = requests.get(f"https://leave-russia.org/{page}", headers=HEAD, timeout=120).text
    all_url = re.search(r'data-all="([^"]+)"', html).group(1).replace("&amp;", "&")
    full = requests.get("https:" + all_url, headers=HEAD, timeout=300).text
    (C.KSE_RAW / f"{page}_all.html").write_text(full, encoding="utf-8")
    print(f"{page}: {full.count('class=\"card ')} companies")
    time.sleep(2)
