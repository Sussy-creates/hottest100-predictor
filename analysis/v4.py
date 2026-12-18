"""Model v4 (18 Dec 2026): chosen by the winner-focused decision rule (analysis/winner_test.py, reports/winner_test.txt).

Two changes from v3, both passing on both seed sets:
  - Spotify on its actual scale: p_sp_cum and p_sp_last4 (within-year percentiles, which saturate at the top) are
    replaced by sp_cum_rel and sp_last4_rel = log1p(streams) - log1p(the year's max) (analysis/scale_test.py, "B").
  - Reddit weight 0.5 instead of 1.0 (still off below 50 ballots).
LOYO 2015-2025 on the final model: 9/11 winners, 10/11 winners in the predicted top 3, typical probability on the
actual winner 24-26% (v3: 8/11, 8/11, 13-15%). After screenshot ballots were added (18 Dec: 2025 went from 77 to
133 ballots) the same rule still picks v4: 8/11 winners (2025's winner now 2nd), 10/11 in the top 3, 22-23%.

LOYO scores are the mean of the two 5-seed winner-test runs (seeds 1,2,3,4,7 and 11-15 = v2's 10 seeds).
  python analysis/v4.py loyo   # calibration from those scores -> config/model_v4_*.json, reports/v4_calibration.txt
  python analysis/v4.py live   # score 2026 -> reports/live_<date>_v4.csv
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd  # noqa: E402
import v2, v3  # noqa: E402
from harness import metrics, summary  # noqa: E402
from reddit_votes import year_votes  # noqa: E402
from scale_test import VARIANTS, add_scale  # noqa: E402

FEATURES = VARIANTS["B"]
W = 0.5
CAL = ROOT / "config/model_v4_calibration.json"          # with the Reddit term
CAL_POP = ROOT / "config/model_v4_pop_calibration.json"  # popularity only (fewer than 50 ballots)


def loyo_scores() -> pd.DataFrame:
    d = ROOT / "data/derived/winner_test"
    a, b = pd.read_parquet(d / "B_s1.parquet"), pd.read_parquet(d / "B_s2.parquet")
    p = a.merge(b[["countdown_year", "song_id", "score"]], on=["countdown_year", "song_id"], suffixes=("", "_2"))
    p["score"] = (p.score + p.score_2) / 2
    p["pred_rank"] = p.groupby("countdown_year").score.rank(ascending=False, method="first")
    return p.drop(columns="score_2")


def main(mode: str) -> None:
    cal_dates = pd.read_csv(ROOT / "config/countdowns.csv").set_index("countdown_year")
    if mode == "loyo":
        pop = loyo_scores()
        rep = []
        for name, p, path in (("popularity only", pop, CAL_POP),
                              ("with Reddit (W=0.5)", v3.blend(pop, pd.read_parquet(ROOT / "data/derived/reddit_votes.parquet"), W), CAL)):
            m = metrics(p); cal = v2.fit_taus(p); cal.update(W=W if path == CAL else 0.0, features=FEATURES, loyo=summary(m))
            path.write_text(json.dumps(cal, indent=1))
            q = pd.concat([v2.add_probs(g, cal, np.random.default_rng(1)) for _, g in p.groupby("countdown_year")])
            if path == CAL:
                q.to_parquet(ROOT / "data/derived/loyo_preds_v4.parquet", index=False)
            rep.append(f"== {name}: {summary(m)}\nper-year winner rank: {' '.join(str(int(x)) for x in m.winner_rank)}\n"
                       + json.dumps({k: v for k, v in cal.items() if k.startswith(("tau", "eps"))}) + v2.calibration_report(q))
        txt = "\n\n".join(rep); (ROOT / "reports/v4_calibration.txt").write_text(txt + "\n"); print(txt)
        return
    f = v2.prepare(add_scale(pd.read_parquet(ROOT / "data/derived/analysis_frame.parquet")))
    live, stamp = v2.live_scores(f, features=FEATURES, transform=add_scale)
    y = int(live.countdown_year.iloc[0])
    votes = year_votes(y, live[["song_id", "title", "artist"]], cal_dates)
    if votes is None:
        votes = live[["countdown_year", "song_id"]].assign(rd_votes=0, rd_ballots=0)
    today = v3.blend(live.drop(columns="score_7d"), votes, W)
    on = today.rd_ballots.max() >= v3.MIN_BALLOTS
    cal = json.loads((CAL if on else CAL_POP).read_text())
    rng = np.random.default_rng(1)
    out = v2.add_probs(today, cal, rng)
    sm = v2.add_probs(v3.blend(live[["countdown_year", "song_id", "score_7d"]].rename(columns={"score_7d": "score"}), votes, W), cal, rng)
    out = out.merge(sm[["song_id", "score", "p_win", "p_top10"]].rename(columns={"score": "score_7d", "p_win": "p_win_7d", "p_top10": "p_top10_7d"}),
                    on="song_id")
    out["pred_rank"] = out.score.rank(ascending=False, method="first").astype(int)
    out = out.sort_values("score_7d", ascending=False)
    out["rank_7d"] = range(1, len(out) + 1)
    out["fair_odds_win_7d"] = (1 / out.p_win_7d).round(1)
    cols = ["rank_7d", "title", "artist", "p_win_7d", "fair_odds_win_7d", "p_top10_7d", "pred_rank", "p_win", "fair_odds_win",
            "p_top5", "p_top10", "fair_odds_top10", "rd_votes", "rd_ballots", "is_aus2", "tj_cum", "sp_cum", "sp_best_rank"]
    out.head(100)[cols].to_csv(ROOT / f"reports/live_{stamp}_v4.csv", index=False)
    print(f"Reddit ballots so far: {int(out.rd_ballots.max())} (Reddit term {'on' if on else 'off'});"
          f" headline averaged over {int(live.smooth_days.iloc[0])} daily snapshots")
    print(out.head(25)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "loyo")
