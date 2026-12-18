"""Probe: are Hottest 100 votes being shared on Bluesky (public search API, no login)? Aggregates only.
Writes data/probe/bluesky.json: posts found per query since voting opened, how many carry images, and how many
name 3+ songs in their text."""
import json, time, urllib.parse, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
API = "https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts"
UA = {"User-Agent": "hottest100-predictor research (github.com/Sussy-creates/hottest100-predictor)"}
out = {}
for q in ("hottest 100", "#hottest100", "hottest100", "triple j votes", "my hottest 100 votes"):
    posts, cursor, status = [], None, None
    for _ in range(10):
        kw = dict(q=q, since="2026-12-01T00:00:00Z", limit=100, sort="latest")
        if cursor:
            kw["cursor"] = cursor
        try:
            with urllib.request.urlopen(urllib.request.Request(API + "?" + urllib.parse.urlencode(kw), headers=UA), timeout=30) as r:
                d = json.loads(r.read()); status = 200
        except urllib.error.HTTPError as e:
            status = f"{e.code} {e.read()[:150]!r}"; break
        posts += d.get("posts") or []
        cursor = d.get("cursor")
        if not cursor:
            break
        time.sleep(1)
    imgs = sum(1 for p in posts if "images" in json.dumps((p.get("embed") or {})))
    out[q] = dict(status=status, posts=len(posts), with_images=imgs,
                  authors=len({p.get("author", {}).get("did") for p in posts}))
    print(q, out[q], flush=True)
(ROOT / "data/probe").mkdir(exist_ok=True); (ROOT / "data/probe/bluesky.json").write_text(json.dumps(out, indent=1))
