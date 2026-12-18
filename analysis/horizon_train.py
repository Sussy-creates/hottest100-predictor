"""Does training on the matching horizon help? For predictions made 30 days before close, compare
  A) train on other years' close snapshots (current practice), score the held-out year at T-30
  B) train on other years' T-30 snapshots, score the held-out year at T-30
with two seed sets; Reddit ballots cut at T-30 (v3 rule). Writes reports/horizon_train.txt."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "src"))
import v2, v3, reddit_votes as rvm
from aus_fix import aus_fixed; from prev_filter import prev_rank; from pairwise_fit import pw
f = pd.read_parquet(ROOT / "data/derived/analysis_frame.parquet")
f["is_aus2"] = aus_fixed(f); f["prev_rank"] = prev_rank(f); f = f[f.prev_rank.isna()]
cal = pd.read_csv(ROOT / "config/countdowns.csv").set_index("countdown_year")
H = int(sys.argv[1]) if len(sys.argv) > 1 else 30
out = []
for seeds in ((1, 2, 3, 4, 7), (21, 22, 23, 24, 25)):
    fit = pw(seeds); rows = []
    for y in range(2015, 2026):
        te = f[(f.snapshot == H) & (f.countdown_year == y)].copy()
        top10 = set(f[(f.snapshot == 0) & (f.countdown_year == y) & (f["rank"] <= 10)].song_id)
        c2 = cal.copy(); t = rvm.close_ts(cal, y) - pd.Timedelta(days=H)
        c2.loc[y, "voting_close_aedt"] = t.tz_convert("Australia/Sydney").strftime("%Y-%m-%dT%H:%M")
        v = rvm.year_votes(y, te[["song_id", "title", "artist"]], c2)
        for name, snap in (("A_close", 0), ("B_matched", H)):
            tr = f[(f.snapshot == snap) & (f.countdown_year != y)]
            g = te.assign(score=fit(tr, te, v2.FEATURES))
            for model, b in (("v2", g), ("v3", v3.blend(g, v) if v is not None else g)):
                b = b.sort_values("score", ascending=False).reset_index(drop=True)
                w = b.index[b["rank"] == 1]
                rows.append(dict(seeds=seeds[0], year=y, train=name, model=model, win=int(b["rank"].iloc[0] == 1),
                                 top10=len(set(b.song_id.head(10)) & top10), logrank_winner=float(np.log1p(w[0])) if len(w) else np.log1p(len(b))))
    out.append(pd.DataFrame(rows))
r = pd.concat(out)
s = r.groupby(["seeds", "model", "train"]).agg(wins=("win", "sum"), top10=("top10", "mean"), logrank=("logrank_winner", "mean")).round(2)
p = r.pivot_table(index=["seeds", "model", "year"], columns="train", values="top10")
s["yrs_worse_vs_A"] = [int((p.loc[(a, m)]["B_matched"] < p.loc[(a, m)]["A_close"]).sum()) if t == "B_matched" else 0 for a, m, t in s.index]
txt = f"Predictions made {H} days before close\n" + s.to_string()
(ROOT / f"reports/horizon_train_T{H}.txt").write_text(txt + "\n"); print(txt)
