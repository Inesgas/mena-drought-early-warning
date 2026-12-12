"""Builds the public dashboard from the latest monthly run.

base.json holds the parts that do not change from month to month (the grid, coastlines, the
hidden-drought and water-bill results of the risk-mapping study, the 2019-2024 alert record).
The outlook, the country series, the dates and the 2025-on verification are refreshed from
outputs/live/. The page is written to site/.
"""
import base64
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LV = ROOT / "outputs" / "live"
SITE = ROOT / "site"
MEN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
MAR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]

d = json.loads((HERE / "base.json").read_text())
oc = pd.read_parquet(LV / "outlook_cells.parquet")
issue = oc.issue.max()
last = oc[oc.issue == issue].pivot_table(index="cell_id", columns="lead", values="p").reset_index()
cl = pd.read_csv(ROOT / "data" / "mena_cells.csv").set_index("cell_id")
lx = np.floor((last.cell_id.map(cl.lon) + 17) / 0.25).astype(int)
ly = np.floor((last.cell_id.map(cl.lat) - 12) / 0.25).astype(int)
d["outlook"] = [[int(a), int(b), int(round(p1 * 100)), int(round(p3 * 100)), int(round(p6 * 100))]
                for a, b, p1, p3, p6 in zip(lx, ly, last[1], last[3], last[6])]
d["outlookMonths"] = {h: (issue + pd.DateOffset(months=h)).strftime("%Y-%m") for h in (1, 3, 6)}
d["issue"] = issue.strftime("%Y-%m")
cc = pd.read_csv(LV / "outlook_country.csv", parse_dates=["issue", "target"])
obs = cc.groupby(["country", "target"]).observed_share.max()
for n, ent in d["explorer"].items():
    q = cc[cc.country == n]
    if q.empty:
        continue
    ts = sorted(q.target.unique())
    ent["t"] = [pd.Timestamp(x).strftime("%Y-%m") for x in ts]
    ent["obs"] = [None if pd.isna(x) else round(float(x), 3) for x in obs.loc[n].reindex(ts)]
    for h in (1, 3, 6):
        s = q[q.lead == h].set_index("target").mean_p.reindex(ts)
        ent["p%d" % h] = [None if pd.isna(x) else round(float(x), 3) for x in s]
    l = q[q.issue == issue].set_index("lead").share_likely
    ent["outlook"] = {int(h): round(float(l[h]), 2) for h in l.index}
sy = cc[(cc.country == "Syria") & (cc.issue == "2024-12-01") & (cc.lead == 3)].iloc[0]
d["syriaCheck"] = {"f": round(float(sy.share_likely), 2), "o": round(float(sy.observed_share), 2), "m": sy.target.strftime("%Y-%m")}
vv = pd.read_csv(LV / "verification.csv").query("forecast == 'p'")
d["verify"] = [{"per": r.period, "h": int(r.lead_months), "bss": r.bss_vs_climatology, "auc": r.auc} for r in vv.itertuples()]

b64 = lambda f: base64.b64encode((HERE / "fonts" / f).read_bytes()).decode()
LATIN = "U+0020-024F,U+2000-206F,U+2212,U+2264,U+2265"
ARABIC = "U+0600-06FF,U+FB50-FDFF,U+FE70-FEFF,U+200C-200F"
face = lambda fam, f, w, rng: '@font-face{font-family:%s;src:url(data:font/woff2;base64,%s) format("woff2");font-weight:%s;font-display:swap;unicode-range:%s}' % (fam, b64(f), w, rng)
fonts = ("<style>" + face("Head", "grotesk.woff2", "300 500", LATIN) + face("Head", "plexar4.woff2", "300 500", ARABIC)
         + face("Head", "grotesk.woff2", "600 900", LATIN) + face("Head", "plexar6.woff2", "600 900", ARABIC)
         + face("Text", "literata.woff2", "300 900", LATIN) + face("Text", "naskh.woff2", "300 900", ARABIC) + "</style>")
page = ((HERE / "template.html").read_text().replace("__FONTS__", fonts).replace("__INLINE__", "")
        .replace("{ISSUE_EN}", f"{MEN[issue.month - 1]} {issue.year}").replace("{ISSUE_AR}", f"{MAR[issue.month - 1]} {issue.year}"))
SITE.mkdir(exist_ok=True)
(SITE / "index.html").write_text(page)
(SITE / "data.json").write_text(json.dumps(d, separators=(",", ":")))
shutil.copytree(HERE / "figs", SITE / "figs", dirs_exist_ok=True)
(SITE / ".nojekyll").write_text("")
print("dashboard built for", d["issue"])
