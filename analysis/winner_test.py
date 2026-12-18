"""Winner-focused decision rule (set 18 Dec 2026, before any of these results were seen).

Aidan bets on the #1, so model changes are now judged on the winner, not the top-10 set:
  1. Main measure: mean log probability given to each year's actual winner, 11-year leave-one-year-out, with the
     win sharpness (tau) for each held-out year fitted on the other ten years only and the freak-winner share eps
     fixed at 0.1. Must improve on both seed sets.
  2. Winners picked (#1 = actual winner) no fewer than the baseline on both seed sets.
  3. No year where the actual winner was in the baseline's top 3 but falls out of the candidate's top 3.
Scored on the final model (v2 popularity score + Reddit ballot term), i.e. what we bet with.

Candidates, decided up front:
  W   Reddit weight 0.5 vs the current 1.0 (on the baseline v2 scores)
  B   Spotify on its actual scale instead of percentiles   (analysis/scale_test.py)
  C   B's scale features added to v2, plus Spotify momentum (analysis/scale_test.py)
  T   winner-weighted training: rank:ndcg with top-3 pairs only (pairwise treats every pair alike, so the
      winner-vs-runner-up pair is one among thousands)

  python analysis/winner_test.py scores <variant> <seedset>   # LOYO scores -> data/derived/winner_test/ (run in Actions)
  python analysis/winner_test.py eval                         # apply the rule -> reports/winner_test.txt
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import v2, v3
from harness import loyo
from pairwise_fit import pw
from scale_test import VARIANTS, add_scale, SEEDSETS

OUT = ROOT / "data/derived/winner_test"
EPS_FIXED = 0.1  # v2's fitted value on all 11 years
TAUS = np.round(np.exp(np.linspace(np.log(0.05), np.log(2), 24)), 4)


def ndcg_top3(seeds):
    import xgboost as xgb
    from h100.model import PARAMS, relevance

    def fit(tr, te, ft):
        tr = tr.sort_values("countdown_year"); groups = tr.groupby("countdown_year").size().to_numpy(); zs = []
        for s in seeds:
            m = xgb.XGBRanker(**{**PARAMS, "objective": "rank:ndcg", "lambdarank_pair_method": "topk",
                                 "lambdarank_num_pair_per_sample": 3}, random_state=s)
            m.fit(tr[ft], relevance(tr["rank"]), group=groups)
            p = m.predict(te[ft]); zs.append((p - p.mean()) / (p.std() + 1e-9))
        return np.mean(zs, axis=0)
    return fit


def scores(variant, ss):
    f = v2.prepare(add_scale(pd.read_parquet(ROOT / "data/derived/analysis_frame.parquet")))
    seeds = SEEDSETS[ss]
    if variant == "T":
        p = loyo(f, v2.FEATURES, fitter=ndcg_top3(seeds))
    else:
        p = loyo(f, VARIANTS[variant], fitter=pw(seeds))
    OUT.mkdir(parents=True, exist_ok=True)
    p[["countdown_year", "song_id", "title", "artist", "rank", "score"]].to_parquet(OUT / f"{variant}_s{ss}.parquet", index=False)


def win_ll(g, t, e):
    pw_ = (1 - e) * v2.win_probs(g.score.values, t) + e / len(g)
    return float(np.log(pw_[(g["rank"] == 1).values].sum()))


def winner_eval(p):
    """Year-out calibrated log P(actual winner), plus the winner's predicted rank, per year."""
    years = {y: g for y, g in p.groupby("countdown_year")}
    rows = []
    for y, g in years.items():
        others = [h for k, h in years.items() if k != y]
        # eps (share spread evenly over the field for freak winners) is fixed, not fitted: when 2021 (the Wiggles
        # cover, a freak) is the held-out year, the other ten years contain no freak, eps fits to 0 and that one year
        # scores log P = -42, swamping the other ten (found on the first W run, 18 Dec; fixed before any other run).
        e = EPS_FIXED
        t = max(TAUS, key=lambda t: sum(win_ll(h, t, e) for h in others))
        r = g.score.rank(ascending=False, method="first")[g["rank"] == 1]
        rows.append(dict(year=y, ll=win_ll(g, t, e), winner_rank=int(r.min()) if len(r) else 999))
    return pd.DataFrame(rows).set_index("year")


def final(p, w):
    old = v3.W; v3.W = w
    try:
        return v3.blend(p, pd.read_parquet(ROOT / "data/derived/reddit_votes.parquet"))
    finally:
        v3.W = old


def evaluate():
    lines = [__doc__.split("Candidates")[0].strip(), ""]
    res = {}
    for ss in ("1", "2"):
        base = OUT / f"v2_s{ss}.parquet"
        if not base.exists():
            continue
        b = pd.read_parquet(base)
        res[("v2 W=1.0 (current)", ss)] = winner_eval(final(b, 1.0))
        res[("W: v2 W=0.5", ss)] = winner_eval(final(b, 0.5))
        res[("v2 popularity only", ss)] = winner_eval(b)
        for v in ("B", "C", "T"):
            fp = OUT / f"{v}_s{ss}.parquet"
            if fp.exists():
                res[(f"{v} (W=1.0)", ss)] = winner_eval(final(pd.read_parquet(fp), 1.0))
                res[(f"{v} (W=0.5)", ss)] = winner_eval(final(pd.read_parquet(fp), 0.5))
    rows = []
    for (name, ss), m in res.items():
        b = res[("v2 W=1.0 (current)", ss)]
        lost_top3 = [y for y in m.index if b.loc[y, "winner_rank"] <= 3 < m.loc[y, "winner_rank"]]
        rows.append(dict(candidate=name, seeds=ss, mean_log_p_winner=round(m.ll.mean(), 3), p_winner_geo=round(float(np.exp(m.ll.mean())), 3),
                         winners=int((m.winner_rank == 1).sum()), winner_top3=int((m.winner_rank <= 3).sum()),
                         lost_top3=" ".join(map(str, lost_top3)) or "-", winner_ranks=" ".join(map(str, m.winner_rank))))
    t = pd.DataFrame(rows)
    lines.append(t.to_string(index=False))
    lines.append("\nVerdict (needs better mean_log_p_winner and winners >= current on both seed sets, lost_top3 empty):")
    for name in t.candidate.unique():
        if name.startswith("v2 W=1.0") or name.startswith("v2 popularity"):
            continue
        ok = []
        for ss in ("1", "2"):
            c = t[(t.candidate == name) & (t.seeds == ss)]; b = t[(t.candidate == "v2 W=1.0 (current)") & (t.seeds == ss)]
            if c.empty or b.empty:
                ok.append(None); continue
            c, b = c.iloc[0], b.iloc[0]
            ok.append(c.mean_log_p_winner > b.mean_log_p_winner and c.winners >= b.winners and c.lost_top3 == "-")
        lines.append(f"  {name}: {'PASS' if all(ok) and None not in ok else 'fail'} {ok}")
    txt = "\n".join(lines); (ROOT / "reports/winner_test.txt").write_text(txt + "\n"); print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "scores":
        scores(sys.argv[2], sys.argv[3])
    else:
        evaluate()
