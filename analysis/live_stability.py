"""Why does the live #1 flip day to day? Score each daily live snapshot (8-18 Dec 2026) with
  base      = v2 as deployed (10 seeds)
  seeds2    = v2 with 10 different seeds
  no_fade   = v2 without p_tj_fade (now-7-day plays / peak 7-day plays: noisy at low play counts)
and report the daily #1 and its win probability (v2 calibration). Writes reports/live_stability.txt."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, xgboost as xgb
import v2
from h100.model import PARAMS, relevance
from h100.rule import add_derived
cal = json.loads((ROOT / "config/model_v2_calibration.json").read_text())
f = v2.prepare(pd.read_parquet(ROOT / "data/derived/analysis_frame.parquet")).sort_values("countdown_year")
groups = f.groupby("countdown_year").size().to_numpy()
def models(feats, seeds):
    return [xgb.XGBRanker(**{**PARAMS, "objective": "rank:pairwise"}, random_state=s).fit(f[feats], relevance(f["rank"]), group=groups) for s in seeds]
V = {"base": (v2.FEATURES, v2.SEEDS), "seeds2": (v2.FEATURES, tuple(range(31, 41))),
     "no_fade": ([c for c in v2.FEATURES if c != "p_tj_fade"], v2.SEEDS)}
M = {k: (ft, models(ft, s)) for k, (ft, s) in V.items()}
plays = pd.read_parquet(ROOT / "data/derived/plays.parquet", columns=["recording_id", "song_id"])
top = plays.groupby(["song_id", "recording_id"]).size().reset_index(name="n").sort_values("n").drop_duplicates("song_id", keep="last")
meta = pd.read_parquet(ROOT / "data/derived/recording_meta.parquet")
aus = top.merge(meta, on="recording_id").set_index("song_id")["aus_any"]
rows = []
for p in sorted((ROOT / "data/live").glob("features_2026-12-*.parquet")):
    if p.stem[-5:] < "12-08":
        continue
    live = add_derived(pd.read_parquet(p)); live["is_aus"] = live.song_id.map(aus).fillna(False).astype(float)
    live = v2.prepare(live)
    row = {"date": p.stem[-5:]}
    for k, (ft, ms) in M.items():
        z = np.mean([(lambda s: (s - s.mean()) / (s.std() + 1e-9))(m.predict(live[ft])) for m in ms], axis=0)
        pw = (1 - cal["eps_win"]) * v2.win_probs(z, cal["tau_win"]) + cal["eps_win"] / len(z)
        o = np.argsort(-pw)
        row[k] = f"{live.title.iloc[o[0]][:14]} {pw[o[0]]:.0%} / {live.title.iloc[o[1]][:14]} {pw[o[1]]:.0%}"
        row[k + "_gap"] = round(z[o[0]] - z[o[1]], 3)
    rows.append(row)
r = pd.DataFrame(rows)
txt = r.to_string(index=False); (ROOT / "reports/live_stability.txt").write_text(txt + "\n"); print(txt)
