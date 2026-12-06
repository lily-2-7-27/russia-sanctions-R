"""Paths for the JCE replication package. Override any of them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _p(env, default):
    return Path(os.environ.get(env, default)).resolve()


# Russian Financial Statements Database (download with code/00_download_rfsd.py)
RFSD_DIR = _p("RFSD_DIR", ROOT / "data" / "rfsd" / "RFSD")
RFSD_GLOB = (RFSD_DIR / "year=*" / "part-0.parquet").as_posix()
RFSD_2021 = (RFSD_DIR / "year=2021" / "part-0.parquet").as_posix()

# Western-designated INNs (OpenSanctions extract used in the paper)
TREATED_CSV = _p("TREATED_CSV", ROOT / "data" / "sanctioned_inns.csv").as_posix()

# KSE Institute #LeaveRussia snapshot (download with code/00_download_kse.py)
KSE_RAW = _p("KSE_RAW", ROOT / "data" / "kse" / "raw")
KSE_CSV = _p("KSE_CSV", ROOT / "data" / "kse" / "kse_leave_russia.csv")
CROSSWALK = ROOT / "data" / "crosswalk_kse_industry_to_okved.csv"

# Intermediate data (rebuilt panel) and results
DERIVED = _p("DERIVED_DIR", ROOT / "data" / "derived")
OUT = ROOT / "output" / "tables"
FIG = ROOT / "output" / "figures"
for d in (DERIVED, OUT, FIG, KSE_RAW, KSE_CSV.parent):
    d.mkdir(parents=True, exist_ok=True)
