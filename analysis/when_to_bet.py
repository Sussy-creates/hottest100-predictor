"""When are the vote samples good enough? For each past year: Reddit ballots by days before close, and v4's
winner pick when predicting d days out (Reddit ballots cut at d; popularity from the T-30 snapshot for d >= 7,
from close for d = 0). Writes reports/when_to_bet.txt."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import v2, v3, v4, reddit_votes as rvm
from scale_test import add_scale
from pairwise_fit import pw
from winner_test import winner_eval
f = add_scale(pd.read_parquet(ROOT / "data/derived/analysis_frame.parquet"))
from aus_fix import aus_fixed; from prev_filter import prev_rank
f["is_aus2"] = aus_fixed(f); f["prev_rank"] = prev_rank(f); f = f[f.prev_rank.isna()]
cal = pd.read_csv(ROOT / "config/countdowns.csv").set_index("countdown_year")
DAYS = (30, 21, 14, 7, 0)
fit = pw((1, 2, 3, 4, 7, 11, 12, 13, 14, 15))
ballots, preds = [], {d: [] for d in DAYS}
for y in range(2015, 2026):
    tr = f[(f.snapshot == 0) & (f.countdown_year != y)]
    sc = {}
    for snap in (30, 0):
        te = f[(f.snapshot == snap) & (f.countdown_year == y)].copy(); te["score"] = fit(tr, te, v4.FEATURES); sc[snap] = te
    row = {"year": y}
    for d in DAYS:
        te = sc[0 if d == 0 else 30]
        c2 = cal.copy(); t = rvm.close_ts(cal, y) - pd.Timedelta(days=d)
        c2.loc[y, "voting_close_aedt"] = t.tz_convert("Australia/Sydney").strftime("%Y-%m-%dT%H:%M")
        v = rvm.year_votes(y, te[["song_id", "title", "artist"]], c2)
        if v is None:
            v = te[["countdown_year", "song_id"]].assign(rd_votes=0, rd_ballots=0)
        row[f"T-{d}"] = int(v.rd_ballots.max())
        preds[d].append(v3.blend(te, v, v4.W))
    ballots.append(row); print(row, flush=True)
b = pd.DataFrame(ballots).set_index("year")
lines = ["Reddit ballots posted by d days before close (v4 uses them from 50)", b.to_string(), "",
         "v4 predicting d days out (popularity at T-30 for d>=7, at close for d=0)"]
for d in DAYS:
    m = winner_eval(pd.concat(preds[d]))
    lines.append(f"T-{d:>2}: winners {int((m.winner_rank == 1).sum())}/11, winner in top 3 {int((m.winner_rank <= 3).sum())}/11,"
                 f" typical P(actual winner) {np.exp(m.ll.mean()):.0%}, winner ranks {' '.join(map(str, m.winner_rank))}")
txt = "\n".join(lines); (ROOT / "reports/when_to_bet.txt").write_text(txt + "\n"); print(txt)
