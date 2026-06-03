"""Parallel downloader for Misviz-REAL test-split images (data acquisition only).

The official `data/.../download_misviz_images.py` is serial with a 2 s sleep
(≈1 h for 1660 images). This threaded version fetches the missing TEST-split
images from `image_url`, falling back to `wayback_image_url` on failure, into
the location the loader expects:
    data/external/arxiv2025-misviz/data/misviz/<image_path>

NOT a model change — pure image download. Idempotent: skips files already on
disk so it can be re-run to fill gaps.

Usage:
    python experiments/download_misviz_real_images.py [--split test] [--workers 24]
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import requests
from PIL import Image

ROOT = "data/external/arxiv2025-misviz/data/misviz"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120 Safari/537.36"}

_lock = threading.Lock()
_done = {"ok": 0, "fail": 0, "skip": 0}


def fetch_one(item, timeout: float) -> str:
    rel = item.get("image_path", "")
    out = os.path.join(ROOT, rel)
    if os.path.exists(out):
        with _lock:
            _done["skip"] += 1
        return "skip"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for key in ("image_url", "wayback_image_url"):
        url = item.get(key)
        if not url:
            continue
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            img = Image.open(BytesIO(r.content)).convert("RGB")
            img.save(out)
            with _lock:
                _done["ok"] += 1
            return "ok"
        except Exception:
            continue
    with _lock:
        _done["fail"] += 1
    return "fail"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=12.0)
    args = ap.parse_args()

    data = json.load(open(os.path.join(ROOT, "misviz.json"), encoding="utf-8"))
    todo = [d for d in data if (args.split is None or d.get("split") == args.split)]
    present = sum(1 for d in todo if os.path.exists(os.path.join(ROOT, d.get("image_path", ""))))
    print(f"[dl] split={args.split}: {len(todo)} samples, {present} already present, "
          f"fetching {len(todo) - present} with {args.workers} workers", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, d, args.timeout) for d in todo]
        for n, _ in enumerate(as_completed(futs), 1):
            if n % 100 == 0:
                print(f"  [{n}/{len(futs)}] ok={_done['ok']} fail={_done['fail']} "
                      f"skip={_done['skip']}", flush=True)

    final = sum(1 for d in todo if os.path.exists(os.path.join(ROOT, d.get("image_path", ""))))
    print(f"[dl] DONE. ok={_done['ok']} fail={_done['fail']} skip={_done['skip']} "
          f"| coverage now {final}/{len(todo)} ({100*final/len(todo):.1f}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
