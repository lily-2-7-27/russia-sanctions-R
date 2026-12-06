#!/usr/bin/env python3
"""
RFSD Sanctions Research — Fast Reconnaissance
===============================================
Answers every open question in ~5-10 minutes, not hours.

  Q1: What columns does RFSD actually have? Is there a sanctions flag?
  Q2: How many sanctioned firms exist with usable financial data?
  Q3: How severe is the survivorship/strategic-firms problem?
  Q4: What does the treatment group look like (sector, size, geography)?
  Q5: Can we match OpenSanctions directly via INN?
  Q6: Does the RFSD GitHub repo contain sanctions matching code?

Run in Claude Code or any environment with network + Python 3.10+:
  pip install duckdb pandas requests --break-system-packages
  python rfsd_recon.py

If duckdb unavailable, falls back to HuggingFace datasets library (slower).
"""

import os, sys, time, json, textwrap

# ── Auto-install essentials ──────────────────────────────────────────────────
def pip(pkg):
    os.system(f"{sys.executable} -m pip install {pkg} --break-system-packages -q 2>/dev/null")

for mod, pkg in [("requests", "requests"), ("pandas", "pandas")]:
    try: __import__(mod)
    except ImportError: pip(pkg)

import requests, pandas as pd

OUT = "rfsd_recon_output"
os.makedirs(OUT, exist_ok=True)
R = []  # Report lines

def log(msg=""):
    print(msg)
    R.append(msg)

def save_report():
    with open(f"{OUT}/DECISION_REPORT.txt", "w") as f:
        f.write("\n".join(R))


# =============================================================================
# PHASE 1: Schema discovery via HuggingFace API (zero download)
# =============================================================================
def phase1_schema():
    log("\n" + "=" * 70)
    log("PHASE 1: SCHEMA DISCOVERY (via API, no download)")
    log("=" * 70)

    schema = {"columns": [], "has_sanctioned": False, "has_strategic": False,
              "has_filed": False, "has_okved": False, "has_region": False,
              "parquet_urls": [], "n_rows": None, "size_bytes": None}

    # ── Method A: HuggingFace datasets-server API ────────────────────────
    # This returns schema + sample rows without downloading any files
    info_urls = [
        "https://datasets-server.huggingface.co/info?dataset=irlspbru/RFSD",
        "https://datasets-server.huggingface.co/first-rows?dataset=irlspbru/RFSD&config=default&split=train",
    ]

    for url in info_urls:
        try:
            resp = requests.get(url, timeout=20)
            if resp.status_code == 200:
                data = resp.json()
                with open(f"{OUT}/hf_api_{url.split('?')[0].split('/')[-1]}.json", "w") as f:
                    json.dump(data, f, indent=2, default=str)

                # Extract column info from /info endpoint
                if "dataset_info" in data:
                    for config_name, config_info in data["dataset_info"].items():
                        features = config_info.get("features", {})
                        if features:
                            schema["columns"] = list(features.keys())
                            schema["n_rows"] = config_info.get("num_rows")
                            schema["size_bytes"] = config_info.get("dataset_size") or config_info.get("download_size")
                            log(f"\n  Columns from /info API: {len(schema['columns'])}")
                            break

                # Extract from /first-rows endpoint
                if "rows" in data:
                    rows = data["rows"]
                    if rows:
                        first_row = rows[0].get("row", {})
                        if not schema["columns"]:
                            schema["columns"] = list(first_row.keys())
                        log(f"  Columns from /first-rows API: {len(schema['columns'])}")

                        # Save sample
                        sample_rows = [r.get("row", {}) for r in rows[:20]]
                        pd.DataFrame(sample_rows).to_csv(f"{OUT}/rfsd_sample.csv", index=False)

                # Extract from features in /first-rows
                if "features" in data:
                    features = data["features"]
                    if isinstance(features, list):
                        schema["columns"] = [f.get("name", f.get("column", "")) for f in features]
                    elif isinstance(features, dict):
                        schema["columns"] = list(features.keys())
                    log(f"  Columns from features: {len(schema['columns'])}")

        except Exception as e:
            log(f"  API {url.split('/')[-1].split('?')[0]} failed: {e}")

    # ── Method B: Dataset card / README for documentation ────────────────
    try:
        resp = requests.get("https://huggingface.co/api/datasets/irlspbru/RFSD", timeout=15)
        if resp.status_code == 200:
            ds_info = resp.json()
            schema["n_rows"] = schema["n_rows"] or ds_info.get("num_rows")
            card = ds_info.get("cardData", {})
            with open(f"{OUT}/hf_dataset_info.json", "w") as f:
                json.dump(ds_info, f, indent=2, default=str)
    except Exception:
        pass

    # ── Method C: Discover Parquet file URLs ─────────────────────────────
    try:
        resp = requests.get("https://huggingface.co/api/datasets/irlspbru/RFSD/parquet", timeout=15)
        if resp.status_code == 200:
            parquet_info = resp.json()
            # Flatten all URLs
            urls = []
            if isinstance(parquet_info, dict):
                for split_name, url_list in parquet_info.items():
                    if isinstance(url_list, list):
                        urls.extend(url_list)
                    elif isinstance(url_list, dict):
                        for sub_list in url_list.values():
                            if isinstance(sub_list, list):
                                urls.extend(sub_list)
            schema["parquet_urls"] = urls
            log(f"  Parquet files found: {len(urls)}")
            for u in urls[:5]:
                log(f"    {u}")
            if len(urls) > 5:
                log(f"    ...and {len(urls) - 5} more")

            with open(f"{OUT}/parquet_urls.json", "w") as f:
                json.dump(urls, f, indent=2)
    except Exception as e:
        log(f"  Parquet URL discovery failed: {e}")

    # ── Method D: Fallback — stream 5 rows via datasets lib ──────────────
    if not schema["columns"]:
        log("\n  API methods failed. Falling back to streaming 5 rows...")
        try:
            pip("datasets")
            from datasets import load_dataset
            ds = load_dataset("irlspbru/RFSD", split="train", streaming=True)
            rows = [next(iter(ds)) for _ in range(5)]
            schema["columns"] = list(rows[0].keys())
            pd.DataFrame(rows).to_csv(f"{OUT}/rfsd_sample.csv", index=False)
            log(f"  Got {len(schema['columns'])} columns via streaming")
        except Exception as e:
            log(f"  FATAL: Cannot discover schema: {e}")
            return schema

    # ── Analyze columns ──────────────────────────────────────────────────
    cols = schema["columns"]
    log(f"\n  Total columns: {len(cols)}")
    log(f"\n  All columns:")
    for c in sorted(cols):
        log(f"    {c}")

    def find(keywords):
        return [c for c in cols if any(kw in c.lower() for kw in keywords)]

    sanc = find(["sanction", "sanctioned", "sdn", "ofac", "blocked", "restrict"])
    strat = find(["strateg", "strategic"])
    filed = find(["filed", "filing", "submit", "report"])
    okved = find(["okved", "nace", "sector", "industry"])
    region = find(["region", "lat", "lon", "geo", "federal", "subject", "fias"])
    ids = find(["inn", "ogrn", "kpp"])

    schema["has_sanctioned"] = len(sanc) > 0
    schema["has_strategic"] = len(strat) > 0
    schema["has_filed"] = len(filed) > 0
    schema["has_okved"] = len(okved) > 0
    schema["has_region"] = len(region) > 0

    schema["col_sanctioned"] = sanc[0] if sanc else None
    schema["col_strategic"] = strat[0] if strat else None
    schema["col_filed"] = filed[0] if filed else None
    schema["col_okved"] = okved
    schema["col_region"] = region
    schema["col_ids"] = ids

    log(f"\n  *** KEY FINDINGS ***")
    log(f"  Sanctions flag:  {sanc if sanc else 'NOT FOUND'}")
    log(f"  Strategic flag:  {strat if strat else 'NOT FOUND'}")
    log(f"  Filing flag:     {filed if filed else 'NOT FOUND'}")
    log(f"  OKVED/sector:    {okved if okved else 'NOT FOUND'}")
    log(f"  Region/geo:      {region[:5] if region else 'NOT FOUND'}")
    log(f"  ID columns:      {ids if ids else 'NOT FOUND'}")
    log(f"  Parquet files:   {len(schema['parquet_urls'])}")
    log(f"  Total rows:      {schema['n_rows']}")

    with open(f"{OUT}/schema.json", "w") as f:
        json.dump(schema, f, indent=2, default=str)

    return schema


# =============================================================================
# PHASE 2: Efficient counting via DuckDB or targeted download
# =============================================================================
def phase2_count(schema):
    log("\n" + "=" * 70)
    log("PHASE 2: SANCTIONED FIRMS ANALYSIS")
    log("=" * 70)

    if not schema["has_sanctioned"]:
        log("\n  No sanctions flag in RFSD. Skipping to OpenSanctions check.")
        log("  You will need to build the matching yourself.")
        return None

    sanc_col = schema["col_sanctioned"]
    strat_col = schema["col_strategic"]
    filed_col = schema["col_filed"]
    parquet_urls = schema["parquet_urls"]

    # ── Method A: DuckDB (fastest — SQL pushdown on remote Parquet) ──────
    try:
        pip("duckdb")
        import duckdb
        log("\n  Using DuckDB for fast Parquet queries...")

        con = duckdb.connect()
        con.execute("INSTALL httpfs; LOAD httpfs;")
        con.execute("SET enable_http_metadata_cache=true;")
        con.execute("SET enable_object_cache=true;")

        # Build the Parquet source. If we have URLs, use them directly.
        # Otherwise construct the hf:// path
        if parquet_urls:
            # Use a UNION of the Parquet files, or glob pattern
            # DuckDB can read a list of URLs
            src = f"read_parquet({parquet_urls})"
        else:
            # Try the hf:// protocol (DuckDB 0.10+ supports this)
            src = "read_parquet('hf://datasets/irlspbru/RFSD/**/*.parquet')"

        # ── Query 1: Year-level aggregates ───────────────────────────────
        # Note: sanctioned/strategic might be bool OR int(0/1) depending on
        # how RFSD authors stored them. CAST to boolean handles both.
        def bool_expr(col):
            return f'CAST("{col}" AS BOOLEAN)'

        sanc_expr = bool_expr(sanc_col)
        cols_select = [f'SUM(CASE WHEN {sanc_expr} THEN 1 ELSE 0 END) AS n_sanctioned']
        cols_select.append('COUNT(*) AS n_total')
        if strat_col:
            strat_expr = bool_expr(strat_col)
            cols_select.append(f'SUM(CASE WHEN {strat_expr} THEN 1 ELSE 0 END) AS n_strategic')
        if filed_col:
            filed_expr = bool_expr(filed_col)
            cols_select.append(f'SUM(CASE WHEN {filed_expr} THEN 1 ELSE 0 END) AS n_filed')
        cols_select.append('SUM(CASE WHEN line_2110 IS NOT NULL AND line_2110 != 0 THEN 1 ELSE 0 END) AS n_has_revenue')
        cols_select.append(f'SUM(CASE WHEN {sanc_expr} AND line_2110 IS NOT NULL AND line_2110 != 0 THEN 1 ELSE 0 END) AS n_sanctioned_has_revenue')

        sql = f"""
            SELECT year, {', '.join(cols_select)}
            FROM {src}
            WHERE year >= 2018 AND year <= 2024
            GROUP BY year
            ORDER BY year
        """

        log(f"\n  Running aggregate query (this may take 1-3 minutes)...")
        t0 = time.time()
        yearly = con.execute(sql).fetchdf()
        log(f"  Done in {time.time()-t0:.1f}s\n")

        log(f"  Year-level summary:")
        log(yearly.to_string(index=False))
        yearly.to_csv(f"{OUT}/yearly_summary.csv", index=False)

        # ── Query 2: Extract ALL sanctioned firm rows ────────────────────
        keep_cols = ["inn", "ogrn", "year", f'"{sanc_col}"']
        if strat_col: keep_cols.append(f'"{strat_col}"')
        if filed_col: keep_cols.append(f'"{filed_col}"')
        keep_cols.extend(["line_2110", "line_2400", "line_1600", "line_1300", "line_1250"])
        for oc in schema["col_okved"][:2]: keep_cols.append(f'"{oc}"')
        for rc in schema["col_region"][:2]: keep_cols.append(f'"{rc}"')

        sql2 = f"""
            SELECT {', '.join(keep_cols)}
            FROM {src}
            WHERE {sanc_expr} AND year >= 2018
        """

        log(f"\n  Extracting all sanctioned firm rows...")
        t0 = time.time()
        sanctioned = con.execute(sql2).fetchdf()
        log(f"  Done in {time.time()-t0:.1f}s")
        log(f"  Sanctioned rows: {len(sanctioned):,}")

        sanctioned.to_parquet(f"{OUT}/sanctioned_firms.parquet", index=False)
        sanctioned.to_csv(f"{OUT}/sanctioned_firms.csv", index=False)

        # ── Query 3: Unique sanctioned INNs ──────────────────────────────
        n_unique = sanctioned["inn"].nunique() if "inn" in sanctioned.columns else 0
        log(f"  Unique sanctioned firms (INN): {n_unique}")

        # ── Query 4: Filing rates for sanctioned vs non-sanctioned ───────
        if filed_col:
            sql3 = f"""
                SELECT year, {sanc_expr} as sanctioned,
                       COUNT(*) as n,
                       SUM(CASE WHEN {filed_expr} THEN 1 ELSE 0 END) as n_filed,
                       ROUND(SUM(CASE WHEN {filed_expr} THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as pct_filed
                FROM {src}
                WHERE year >= 2018 AND year <= 2024
                GROUP BY year, sanctioned
                ORDER BY year, sanctioned
            """
            log(f"\n  Filing rates by sanctions status:")
            filing = con.execute(sql3).fetchdf()
            log(filing.to_string(index=False))
            filing.to_csv(f"{OUT}/filing_rates.csv", index=False)

        # ── Query 5: Sanctioned firms by sector ──────────────────────────
        if schema["col_okved"]:
            okved_col = schema["col_okved"][0]
            sql4 = f"""
                SELECT "{okved_col}", COUNT(DISTINCT inn) as n_firms,
                       SUM(line_2110) as total_revenue_2021
                FROM {src}
                WHERE {sanc_expr} AND year = 2021
                GROUP BY "{okved_col}"
                ORDER BY n_firms DESC
            """
            log(f"\n  Sanctioned firms by sector (2021):")
            sectors = con.execute(sql4).fetchdf()
            log(sectors.head(15).to_string(index=False))
            sectors.to_csv(f"{OUT}/sanctioned_by_sector.csv", index=False)

        # ── Query 6: Revenue distribution of sanctioned firms ────────────
        sql5 = f"""
            SELECT
                COUNT(*) as n,
                ROUND(AVG(line_2110), 0) as mean_revenue,
                ROUND(MEDIAN(line_2110), 0) as median_revenue,
                MIN(line_2110) as min_revenue,
                MAX(line_2110) as max_revenue,
                SUM(CASE WHEN line_2110 > 1000000 THEN 1 ELSE 0 END) as "n_>1B_RUB",
                SUM(CASE WHEN line_2110 > 10000000 THEN 1 ELSE 0 END) as "n_>10B_RUB",
                SUM(CASE WHEN line_2110 > 100000000 THEN 1 ELSE 0 END) as "n_>100B_RUB"
            FROM {src}
            WHERE {sanc_expr} AND year = 2021
              AND line_2110 IS NOT NULL AND line_2110 > 0
        """
        log(f"\n  Revenue distribution of sanctioned firms (2021, thousands RUB):")
        rev_dist = con.execute(sql5).fetchdf()
        log(rev_dist.to_string(index=False))

        # ── Query 7: Strategic × Sanctioned overlap ──────────────────────
        if strat_col:
            sql6 = f"""
                SELECT
                    SUM(CASE WHEN {sanc_expr} AND {strat_expr} THEN 1 ELSE 0 END) as both,
                    SUM(CASE WHEN {sanc_expr} AND NOT {strat_expr} THEN 1 ELSE 0 END) as sanctioned_only,
                    SUM(CASE WHEN NOT {sanc_expr} AND {strat_expr} THEN 1 ELSE 0 END) as strategic_only,
                    SUM(CASE WHEN NOT {sanc_expr} AND NOT {strat_expr} THEN 1 ELSE 0 END) as neither
                FROM {src}
                WHERE year = 2023
            """
            log(f"\n  Strategic × Sanctioned overlap (2023):")
            overlap = con.execute(sql6).fetchdf()
            log(overlap.to_string(index=False))
            overlap.to_csv(f"{OUT}/strategic_sanctioned_overlap.csv", index=False)

        con.close()
        return sanctioned

    except Exception as e:
        log(f"\n  DuckDB method failed: {e}")
        log(f"  Falling back to datasets library (slower)...")

    # ── Method B: HuggingFace datasets with column projection ────────────
    try:
        pip("datasets")
        from datasets import load_dataset

        # Only load the columns we need
        needed = ["inn", "year", sanc_col, "line_2110"]
        if strat_col: needed.append(strat_col)
        if filed_col: needed.append(filed_col)

        log(f"\n  Loading RFSD with column projection: {needed}")
        log(f"  (This will be slower than DuckDB — may take 10-30 min)")

        ds = load_dataset("irlspbru/RFSD", split="train", streaming=True)

        sanctioned_rows = []
        year_counts = {}
        t0 = time.time()
        n = 0

        for row in ds:
            n += 1
            year = row.get("year")
            if year is None or year < 2018 or year > 2024:
                continue

            is_sanc = bool(row.get(sanc_col))
            year_key = (year, is_sanc)
            year_counts[year_key] = year_counts.get(year_key, 0) + 1

            if is_sanc:
                sanctioned_rows.append({k: row.get(k) for k in needed if k in row})

            if n % 2_000_000 == 0:
                log(f"  ...{n:,} rows, {len(sanctioned_rows):,} sanctioned, {time.time()-t0:.0f}s")

        log(f"  Done: {n:,} total rows in {time.time()-t0:.0f}s")

        sanctioned = pd.DataFrame(sanctioned_rows)
        sanctioned.to_csv(f"{OUT}/sanctioned_firms.csv", index=False)

        log(f"\n  Sanctioned firm-year obs (2018-2024): {len(sanctioned):,}")
        log(f"  Unique sanctioned INNs: {sanctioned['inn'].nunique() if 'inn' in sanctioned.columns else '?'}")

        return sanctioned

    except Exception as e:
        log(f"\n  FATAL: Cannot analyze RFSD: {e}")
        return None


# =============================================================================
# PHASE 3: OpenSanctions data check
# =============================================================================
def phase3_opensanctions():
    log("\n" + "=" * 70)
    log("PHASE 3: OPENSANCTIONS CHECK")
    log("=" * 70)

    # Check the detailed JSON format (has INN fields, unlike simple CSV)
    endpoints = [
        ("Index", "https://data.opensanctions.org/datasets/latest/sanctions/index.json"),
        ("Russia entities", "https://www.opensanctions.org/api/entities?countries=ru&schema=Company&limit=5"),
    ]

    for name, url in endpoints:
        try:
            resp = requests.get(url, timeout=15,
                              headers={"Accept": "application/json"})
            if resp.status_code == 200:
                data = resp.json()
                with open(f"{OUT}/opensanctions_{name.replace(' ', '_')}.json", "w") as f:
                    json.dump(data, f, indent=2, default=str, ensure_ascii=False)
                log(f"\n  {name}: OK")
                if isinstance(data, dict):
                    log(f"    Keys: {list(data.keys())[:10]}")
                    # Count entities
                    if "results" in data:
                        log(f"    Results: {len(data['results'])}")
                    if "resources" in data:
                        log(f"    Resources: {len(data['resources'])}")
                        for r in data["resources"]:
                            log(f"      {r.get('path', '?')} ({r.get('mime_type', '?')})")
            else:
                log(f"\n  {name}: HTTP {resp.status_code}")
        except Exception as e:
            log(f"\n  {name}: Failed ({e})")

    # Download the targets.simple.csv header to check for INN
    try:
        url = "https://data.opensanctions.org/datasets/latest/sanctions/targets.simple.csv"
        resp = requests.get(url, timeout=30, stream=True)
        resp.raise_for_status()

        # Read first 100KB
        chunk = b""
        for c in resp.iter_content(chunk_size=100_000):
            chunk += c
            if len(chunk) >= 100_000:
                break
        resp.close()

        text = chunk.decode("utf-8", errors="replace")
        lines = text.split("\n")
        header = lines[0]

        log(f"\n  targets.simple.csv header:")
        log(f"    {header}")

        # Count Russia entries
        russia_lines = [l for l in lines[1:] if l and ("Russia" in l or ";ru;" in l.lower())]
        log(f"  Russia-related in first {len(lines)} rows: {len(russia_lines)}")

        # Check for INN/tax ID
        has_inn = any(kw in header.lower() for kw in ["inn", "taxid", "tax_id", "registrationid"])
        log(f"  Has INN/tax field in simple CSV: {has_inn}")

        with open(f"{OUT}/opensanctions_header.txt", "w") as f:
            f.write(header)
            f.write(f"\n\nFirst 5 Russia lines:\n")
            for l in russia_lines[:5]:
                f.write(l + "\n")

        # Also check the detailed entities format
        nested_url = "https://data.opensanctions.org/datasets/latest/sanctions/entities.ftm.json"
        log(f"\n  Checking entities.ftm.json availability...")
        resp2 = requests.head(nested_url, timeout=10)
        log(f"    Status: {resp2.status_code}, Size: {resp2.headers.get('content-length', '?')} bytes")

    except Exception as e:
        log(f"\n  OpenSanctions CSV check failed: {e}")


# =============================================================================
# PHASE 4: RFSD GitHub repo
# =============================================================================
def phase4_github():
    log("\n" + "=" * 70)
    log("PHASE 4: RFSD GITHUB REPO")
    log("=" * 70)

    try:
        resp = requests.get("https://api.github.com/repos/irlcode/RFSD/git/trees/main?recursive=1",
                           timeout=15)
        if resp.status_code == 200:
            tree = resp.json().get("tree", [])
            log(f"\n  Repo files ({len(tree)} total):")
            for item in tree:
                path = item.get("path", "")
                log(f"    {path}")

            # Find sanctions-related files
            sanction_files = [t for t in tree if any(kw in t["path"].lower()
                             for kw in ["sanction", "match", "opensanction", "flag", "strategic"])]
            if sanction_files:
                log(f"\n  *** SANCTIONS-RELATED FILES FOUND: ***")
                for sf in sanction_files:
                    log(f"    {sf['path']}")
                    # Download each one
                    if sf.get("type") == "blob":
                        try:
                            raw_url = f"https://raw.githubusercontent.com/irlcode/RFSD/main/{sf['path']}"
                            resp2 = requests.get(raw_url, timeout=15)
                            if resp2.status_code == 200:
                                fname = sf['path'].replace('/', '_')
                                with open(f"{OUT}/github_{fname}", "w") as f:
                                    f.write(resp2.text)
                                log(f"      Downloaded → {OUT}/github_{fname}")
                                # Show first 50 lines
                                for line in resp2.text.split("\n")[:30]:
                                    log(f"        {line}")
                        except Exception:
                            pass
            else:
                log(f"\n  No sanctions-related files found in repo.")
                log(f"  The matching may be in the paper's supplementary materials only.")
        else:
            log(f"\n  GitHub API returned {resp.status_code}")
    except Exception as e:
        log(f"\n  GitHub check failed: {e}")


# =============================================================================
# DECISION REPORT
# =============================================================================
def phase5_decision(schema, sanctioned):
    log("\n" + "=" * 70)
    log("DECISION REPORT")
    log("=" * 70)

    has_flag = schema["has_sanctioned"]

    log(f"\n  RFSD sanctions flag present: {'YES' if has_flag else 'NO'}")
    log(f"  RFSD strategic flag present: {'YES' if schema['has_strategic'] else 'NO'}")
    log(f"  RFSD filing flag present:    {'YES' if schema['has_filed'] else 'NO'}")
    log(f"  RFSD OKVED/sector present:   {'YES' if schema['has_okved'] else 'NO'}")
    log(f"  RFSD region/geo present:     {'YES' if schema['has_region'] else 'NO'}")

    if has_flag and sanctioned is not None and len(sanctioned) > 0:
        n_unique = sanctioned["inn"].nunique() if "inn" in sanctioned.columns else 0
        n_post = len(sanctioned[sanctioned["year"] >= 2022]) if "year" in sanctioned.columns else 0
        n_rev = 0
        if "year" in sanctioned.columns and "line_2110" in sanctioned.columns:
            mask = (sanctioned["year"] >= 2022) & sanctioned["line_2110"].notna() & (sanctioned["line_2110"] != 0)
            n_rev = mask.sum()

        log(f"\n  Unique sanctioned firms:              {n_unique}")
        log(f"  Sanctioned firm-years (post-2022):     {n_post}")
        log(f"  With non-zero revenue (post-2022):     {n_rev}")

        log(f"\n  {'─'*60}")
        log(f"  RESEARCH DESIGN RECOMMENDATION:")
        log(f"  {'─'*60}")

        if n_rev >= 300:
            log(f"""
  SCENARIO A: Treatment group SUFFICIENT ({n_rev} usable post-2022 obs)
  
  → Full three-result design is viable:
    Result 1: Direct designation effect (matched DiD)
    Result 2: Spillover effects on non-sanctioned firms (main contribution)
    Result 3: Disclosure/opacity effect
  
  → Matching: CEM on {'OKVED × ' if schema['has_okved'] else ''}{'region × ' if schema['has_region'] else ''}revenue size
  → Next step: Download full RFSD for 2018-2024, build panel""")

        elif n_rev >= 100:
            log(f"""
  SCENARIO B: Treatment group MARGINAL ({n_rev} usable post-2022 obs)
  
  → Two-result design recommended:
    Result 1: Direct effect presented as lower bound (limited power)
    Result 2: Spillover effects (main contribution, uses full population)
    Result 3: Disclosure/opacity (well-powered with filing flag)
  
  → The survivorship problem likely biases Result 1 toward zero
  → Next step: Investigate which sanctioned firms are missing and why""")

        elif n_rev >= 30:
            log(f"""
  SCENARIO C: Treatment group SMALL ({n_rev} usable post-2022 obs)
  
  → Pivot design:
    Primary: Disclosure paper — sanctions → opacity → information loss
    Secondary: Spillover effects on non-sanctioned firms
    Appendix: Direct effect with wide confidence intervals
  
  → The missing data IS the story
  → Next step: Characterize who stopped filing and when""")

        else:
            log(f"""
  SCENARIO D: Treatment group INSUFFICIENT ({n_rev} usable post-2022 obs)
  
  → Full pivot to disclosure/opacity paper:
    "Sanctions and the Information Black Hole"
    Main finding: sanctions caused systematic data disappearance
    This is novel, publishable, and policy-relevant
  
  → Or supplement RFSD with MOEX-listed firms (market data + IFRS)
  → Next step: Quantify the filing rate collapse""")

    elif not has_flag:
        log(f"""
  SCENARIO E: No sanctions flag in public RFSD
  
  → Must build OpenSanctions → RFSD matching
  → Check the RFSD GitHub repo output above for matching code
  → If matching code exists: replicate it (~1 week)
  → If not: INN match + fuzzy Russian name match + manual review (~2-3 weeks)
  → Estimated treatment group: 500-1,200 firms (based on external data)
  → After matching, re-run this recon to get Scenario A-D assessment""")

    # ── Matching feasibility ──
    matching_vars = []
    if schema["has_okved"]: matching_vars.append("OKVED sector")
    if schema["has_region"]: matching_vars.append("Region/geography")
    matching_vars.append("Revenue size (line_2110)")
    matching_vars.append("Asset size (line_1600)")

    log(f"\n  Available matching variables: {', '.join(matching_vars)}")

    if schema["has_okved"] and schema["has_region"]:
        log(f"  → CEM matching: EXCELLENT — sector × region × size cells")
    elif schema["has_okved"]:
        log(f"  → CEM matching: GOOD — sector × size cells")
    else:
        log(f"  → CEM matching: LIMITED — size-based only")

    log(f"\n  All output files in: {OUT}/")
    save_report()
    log(f"  Report saved to: {OUT}/DECISION_REPORT.txt")


# =============================================================================
# MAIN
# =============================================================================
def main():
    log("=" * 70)
    log("RFSD SANCTIONS RESEARCH — FAST RECONNAISSANCE")
    log(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 70)

    schema = phase1_schema()
    if not schema["columns"]:
        log("\nFATAL: Could not discover RFSD schema. Check network.")
        save_report()
        return

    sanctioned = phase2_count(schema)
    phase3_opensanctions()
    phase4_github()
    phase5_decision(schema, sanctioned)

    log(f"\n{'='*70}")
    log(f"DONE. Read {OUT}/DECISION_REPORT.txt for next steps.")
    log(f"{'='*70}")

if __name__ == "__main__":
    main()
