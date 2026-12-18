"""Read Hottest 100 vote screenshots posted on Reddit (OCR), so image ballots count like text ballots.

Since 2025 most Reddit voters share a screenshot of their triple j vote confirmation instead of typing their list
(2025: 318 image comments; 2026 megathread: ~50 images vs 12 typed ballots). For each year, every i.redd.it /
preview.redd.it image in a vote-thread comment, and every image post (direct image or gallery), is downloaded and
read with tesseract. Only the OCR text is kept (no images are committed):
  data/raw/reddit/<year>_images_ocr.jsonl   source (comment|post), id, post_id, author, created_utc, url, text
Already-read URLs are skipped, so daily runs only read new images. analysis/reddit_votes.py appends this text to
the comment (or treats an image post as a comment) before looking for ballots.

Usage: python scripts/ocr_reddit_images.py [year ...]   (default: 2026). Needs tesseract-ocr and Pillow.
"""
import io, json, re, subprocess, sys, time, urllib.request
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) hottest100-predictor research (github.com/Sussy-creates/hottest100-predictor)"}
IMG = re.compile(r"https?://(?:i|preview)\.redd\.it/[^\s\)\]\"']+", re.I)


def ocr(url):
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url.replace("&amp;", "&"), headers=UA), timeout=40) as r:
                im = Image.open(io.BytesIO(r.read()))
            break
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:120]; time.sleep(3 * (i + 1))
    else:
        return None, err
    im = ImageOps.grayscale(im.convert("RGB"))
    if im.width < 1400:
        im = im.resize((im.width * 2, im.height * 2))
    texts = []
    for variant in (im, ImageOps.invert(im)):  # share cards can be light-on-dark
        buf = io.BytesIO(); variant.save(buf, format="PNG")
        r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "4"], input=buf.getvalue(), capture_output=True)
        texts.append(r.stdout.decode("utf-8", "replace"))
    return "\n".join(texts), None


def main(years):
    for y in years:
        d = ROOT / "data/raw/reddit"
        out = d / f"{y}_images_ocr.jsonl"
        done = {json.loads(l)["url"] for l in out.read_text().splitlines()} if out.exists() else set()
        todo = []
        if (d / f"{y}_comments.jsonl").exists():
            for l in (d / f"{y}_comments.jsonl").read_text().splitlines():
                c = json.loads(l)
                for u in IMG.findall(c.get("body") or ""):
                    todo.append(dict(source="comment", id=c["id"], post_id=c["post_id"], author=c["author"], created_utc=c["created_utc"], url=u))
        if (d / f"{y}_posts.jsonl").exists():
            for l in (d / f"{y}_posts.jsonl").read_text().splitlines():
                p = json.loads(l)
                us = list(p.get("images") or [])
                if re.match(r"https?://i\.redd\.it/", p.get("url") or ""):
                    us.append(p["url"])
                for u in us:
                    todo.append(dict(source="post", id=p["id"], post_id=p["id"], author=p["author"], created_utc=p["created_utc"], url=u))
        todo = [t for t in todo if t["url"] not in done]
        ok = bad = 0
        with open(out, "a") as fh:
            for t in todo:
                text, err = ocr(t["url"])
                if text is None:
                    bad += 1; print("failed", t["url"], err, flush=True); continue
                fh.write(json.dumps({**t, "text": text}, ensure_ascii=False) + "\n"); fh.flush(); ok += 1
                time.sleep(1)
        print(y, f"{len(todo)} new images: {ok} read, {bad} failed; {len(done) + ok} in total", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2026])
