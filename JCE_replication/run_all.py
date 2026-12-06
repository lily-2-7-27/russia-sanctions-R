"""Run the full JCE revision pipeline in order. Usage: python run_all.py [--skip-download]"""
import os
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent / "code"
steps = ["00_download_rfsd.py", "00_download_kse.py", "01_parse_kse.py", "02_build_panel.py",
         "03_replicate_baseline.py", "04_mechanism_ddd.py", "05_mechanism_checks.py",
         "06_selection.py", ("06_selection.py", {"EXCL_REV": "1"}), "07_alt_did.py", "08_figures.py"]
if "--skip-download" in sys.argv:
    steps = steps[2:]
for s in steps:
    script, env = (s, {}) if isinstance(s, str) else s
    print(f"\n=== {script} {env or ''}", flush=True)
    subprocess.run([sys.executable, str(CODE / script)], check=True, env={**os.environ, **env})
print("\nAll steps finished. Results: output/tables, output/figures")
