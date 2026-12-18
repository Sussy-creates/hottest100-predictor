"""Decision-rule test: Spotify on its actual scale and momentum, not only within-year percentiles.

Percentiles saturate at the top: the 2026 leaders all sit at the 99th-100th percentile on every Spotify feature
although their streams differ (the cure 26.8M, Nicole Kidman 15.0M), so the model separates them on noisy
triple j features. New features, computed within each year among that year's candidates:
  sp_cum_rel   = log1p(sp_cum)   - log1p(year max)   (0 for the year's most-streamed song; scale-free across years)
  sp_last4_rel = log1p(sp_last4) - log1p(year max)
  p_sp_accel   = percentile of streams in the last 4 weeks / the 4 before (already built, not used by v2)
  sp_recent    = sp_last4 / sp_cum (share of a song's streams that came in the last 4 weeks)
Variants: A = v2 + the two rel features; B = v2 with p_sp_cum / p_sp_last4 replaced by them; C = A + momentum.
Usage: python analysis/scale_test.py <seed set 1|2> [variant ...]; appends to reports/scale_test.csv."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import v2
from harness import loyo, metrics, summary
from pairwise_fit import pw

REL = ["sp_cum_rel", "sp_last4_rel"]
MOM = ["p_sp_accel", "sp_recent"]


def add_scale(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy(); g = f.groupby(["countdown_year", "snapshot"])
    for c in ("sp_cum", "sp_last4"):
        x = np.log1p(f[c].astype(float)); f[c + "_rel"] = x - x.groupby([f.countdown_year, f.snapshot]).transform("max")
    f["sp_recent"] = f.sp_last4 / (f.sp_cum + 1)
    return f


VARIANTS = {"v2": v2.FEATURES,
            "A": v2.FEATURES + REL,
            "B": [c for c in v2.FEATURES if c not in ("p_sp_cum", "p_sp_last4")] + REL,
            "C": v2.FEATURES + REL + MOM}
SEEDSETS = {"1": (1, 2, 3, 4, 7), "2": (11, 12, 13, 14, 15)}

if __name__ == "__main__":
    ss = sys.argv[1]; names = sys.argv[2:] or list(VARIANTS)
    f = v2.prepare(add_scale(pd.read_parquet(ROOT / "data/derived/analysis_frame.parquet")))
    out = ROOT / "reports/scale_test.csv"
    for n in names:
        m = metrics(loyo(f, VARIANTS[n], fitter=pw(SEEDSETS[ss]))); s = summary(m)
        s.update(variant=n, seeds=ss, per_year_top10=" ".join(map(str, m.top10)), per_year_winner=" ".join(str(int(x)) for x in m.winner_rank))
        print(s, flush=True)
        pd.DataFrame([s]).to_csv(out, mode="a", header=not out.exists(), index=False)
