"""Parse the KSE Institute #LeaveRussia company lists (downloaded 2026-12-05) into one CSV.

Input : data/kse/raw/{companies-that-exited,leaving-companies,staying-companies}_all.html
Output: data/kse/kse_leave_russia.csv
Source: https://leave-russia.org (KSE Institute). Money fields are in USD millions as shown on the site.
"""
import html
import os
import re

import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402  (paths; override with environment variables)


RAW = str(C.KSE_RAW)
OUT = str(C.KSE_CSV)

LISTS = {"companies-that-exited": "exited", "leaving-companies": "leaving", "staying-companies": "staying"}


def text(s):
    return html.unescape(re.sub(r"<[^>]+>", " ", s)).strip()


def num(s):
    s = (s or "").replace(",", "").replace(" ", "")
    try:
        return float(s)
    except ValueError:
        return None


rows = []
for fname, lst in LISTS.items():
    h = open(os.path.join(RAW, f"{fname}_all.html"), encoding="utf-8").read()
    starts = [m.start() for m in re.finditer(r'<div data-link="//leave-russia\.org/[^"]+" class="card ', h)]
    starts.append(len(h))
    for a, b in zip(starts[:-1], starts[1:]):
        c = h[a:b]
        slug = re.search(r'data-link="//leave-russia\.org/([^"]+)"', c).group(1)
        cls = re.search(r'class="card ([^"]*)"', c).group(1).strip()
        name = re.search(r'<div class="annotation"><div><div>(.*?)</div>', c)
        status = re.search(r'<div class="label status[^"]*">.*?<span>(.*?)</span>(.*?)</a>', c, re.S)
        country = re.search(r'<div class="label country[^"]*"><a[^>]*>(.*?)</a>', c, re.S)
        industry = re.findall(r'<div class="label industry[^"]*"><a[^>]*>(.*?)</a>', c, re.S)
        stats = dict(
            (text(k), text(v))
            for k, v in re.findall(r"<div><div>([^<]*?)</div><div>([^<]*?)</div></div>", c)
        )
        date = re.search(r'<div class="date">(.*?)<span>', c, re.S)
        rows.append(
            {
                "list": lst,
                "slug": slug,
                "name": text(name.group(1)) if name else slug,
                "status_group": text(status.group(1)) if status else None,
                "status": text(status.group(2)) if status else None,
                "card_class": cls,
                "country": text(country.group(1)) if country else None,
                "industry": "; ".join(text(i) for i in industry) or None,
                "revenue_rf_musd": num(stats.get("Revenue(RF), mln.USD")),
                "assets_rf_musd": num(stats.get("Assets(RF), mln.USD")),
                "capital_rf_musd": num(stats.get("Capital(RF), mln.USD")),
                "global_revenue_musd": num(stats.get("Glob.Revenue, mln.USD")),
                "staff_rf_2021": num(stats.get("Staff(RF), 2021")),
                "taxes_rf_musd": num(stats.get("Taxes(RF), mln.USD")),
                "decision_date": text(date.group(1)) if date else None,
            }
        )

df = pd.DataFrame(rows)
df["decision_date"] = pd.to_datetime(df["decision_date"], format="%B %d, %Y", errors="coerce")
df = df.drop_duplicates(subset=["slug"])
df.to_csv(OUT, index=False, encoding="utf-8")

print(f"Companies: {len(df)}  -> {OUT}")
print(df.groupby(["list", "status"]).size().to_string())
print("\nNon-missing:", df.notna().sum().to_string(), sep="\n")
print("\nIndustries (top 40 by count):")
print(df["industry"].value_counts().head(40).to_string())
print("\nRevenue(RF) total by list, USD bn:", (df.groupby("list")["revenue_rf_musd"].sum() / 1000).round(1).to_dict())
