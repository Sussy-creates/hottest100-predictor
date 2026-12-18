"""Decision-rule test: v2 without p_tj_fade (the feature behind the live #1 flipping day to day; see
reports/live_stability.txt). 11-year LOYO, two seed sets, v2 vs v2-minus-fade. Writes reports/fade_test.csv."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
import v2
from harness import loyo, metrics, summary
from pairwise_fit import pw
f = v2.prepare(pd.read_parquet(ROOT / "data/derived/analysis_frame.parquet"))
rows = []
for seeds in ((1, 2, 3, 4, 7), (11, 12, 13, 14, 15)):
    for name, ft in (("v2", v2.FEATURES), ("v2 - fade", [c for c in v2.FEATURES if c != "p_tj_fade"])):
        m = metrics(loyo(f, ft, fitter=pw(seeds))); s = summary(m)
        s.update(name=name, seeds=str(seeds), per_year_top10=" ".join(map(str, m.top10)),
                 per_year_winner=" ".join(str(int(x)) for x in m.winner_rank))
        print(s, flush=True); rows.append(s)
pd.DataFrame(rows).to_csv(ROOT / "reports/fade_test.csv", index=False)
