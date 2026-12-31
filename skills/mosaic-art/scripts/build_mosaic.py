#!/usr/bin/env python3
"""Photo-mosaic builder: pool extraction, cached tile thumbnails, colour matching.

This file is bundled with the mosaic-art skill. Pillow is required; numpy is
strongly recommended (the stdlib fallback gives identical assignments but is
much slower).

Subcommands
  extract --root DIR --out DIR [--exclude GLOB ...] [--min-width 200]
      Walk DIR for png/jpg/jpeg/webp and write OUT/pool.json plus
      OUT/extract_report.json. Source files are never moved or changed.

  mosaic --source FILE --pool OUT/pool.json --out FILE.png
         [--crop x,y,w,h] [--long 2400] [--tile 48] [--tint 0.25]
         [--global-alpha 0.08] [--reuse-penalty 2] [--seed 1] [--rebuild-cache]
      Build a still mosaic. The tile thumbnails are cached in
      OUT_DIR/tiles_t<tile>.cache next to pool.json.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter

from PIL import Image

try:  # numpy is optional; the stdlib path produces the same assignments
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

EXTS = {".png", ".jpg", ".jpeg", ".webp"}
SKIP_DIR_NAMES = {"node_modules", ".git", "__pycache__"}
EXCLUDE_MARKER = ".mosaic-exclude"  # drop this empty file in a folder to exclude it
OUTPUT_PREFIX = "mosaic_"           # previously generated outputs are never pool material
CACHE_VERSION = 1
THUMB_ALGO = "center-square-lanczos-box1-v1"
NEIGHBOUR_PENALTY = 10**9           # forbids the same tile in the 4-neighbourhood


def is_cache_dir(name: str) -> bool:
    return "cache" in name.lower()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------

def cmd_extract(args) -> int:
    root = os.path.abspath(os.path.expanduser(args.root))
    out = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(out, exist_ok=True)
    excludes = args.exclude or []

    scanned = 0
    skipped = Counter()
    candidates = []
    for dirpath, dirnames, filenames in os.walk(root):
        if EXCLUDE_MARKER in filenames:
            skipped["folder_marked_excluded"] += 1
            dirnames[:] = []
            continue
        kept = []
        for d in dirnames:
            if d in SKIP_DIR_NAMES or is_cache_dir(d):
                skipped["dir_excluded"] += 1
            else:
                kept.append(d)
        dirnames[:] = sorted(kept)
        for fn in sorted(filenames):
            if os.path.splitext(fn)[1].lower() not in EXTS:
                continue
            if fn.startswith(OUTPUT_PREFIX):
                skipped["own_mosaic_output"] += 1
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root)
            if any(fnmatch.fnmatch(rel, pat) for pat in excludes):
                skipped["user_exclude_glob"] += 1
                continue
            scanned += 1
            candidates.append(path)

    pool, seen_hash = [], {}
    folder_counts = Counter()
    unreadable = too_narrow = duplicates = 0
    for path in sorted(candidates):
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception:
            unreadable += 1
            continue
        if min(w, h) < args.min_width:
            too_narrow += 1
            continue
        digest = sha256_file(path)
        if digest in seen_hash:
            duplicates += 1
            continue
        seen_hash[digest] = path
        rel = os.path.relpath(path, root)
        top = rel.split(os.sep)[0] if os.sep in rel else "(root)"
        folder_counts[top] += 1
        pool.append({"path": path, "rel": rel, "sha256": digest, "w": w, "h": h, "folder": top})

    report = {
        "root": root,
        "images_found": scanned,
        "excluded": dict(skipped),
        "unreadable": unreadable,
        "too_small": too_narrow,
        "duplicates_removed": duplicates,
        "unique_pool_size": len(pool),
        "folder_breakdown": dict(folder_counts.most_common()),
        "rights_reminder": "Only images you own or are licensed to use as mosaic material.",
    }
    with open(os.path.join(out, "pool.json"), "w", encoding="utf-8") as f:
        json.dump(pool, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "extract_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Tile cache: one file per tile size, next to pool.json.
# Layout: one line of JSON header, then raw RGB thumbnails (tile*tile*3 bytes
# each, in header order). Written to a .tmp file and swapped in with os.replace.
# ---------------------------------------------------------------------------

def cache_path(pool_path: str, tile: int) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(pool_path)), f"tiles_t{tile}.cache")


def thumbnail(path: str, tile: int) -> Image.Image:
    """Centre-square crop resized to tile x tile."""
    with Image.open(path) as im:
        im.draft("RGB", (tile * 2, tile * 2))  # fast JPEG downscale when possible
        im = im.convert("RGB")
        s = min(im.size)
        l = (im.width - s) // 2
        t = (im.height - s) // 2
        return im.crop((l, t, l + s, t + s)).resize((tile, tile), Image.LANCZOS)


def read_cache(path: str, tile: int) -> dict:
    """Return {sha256: (colour_or_None, raw_memoryview)}; {} if unusable."""
    try:
        with open(path, "rb") as f:
            blob = f.read()
        nl = blob.index(b"\n")
        meta = json.loads(blob[:nl].decode("utf-8"))
    except (OSError, ValueError, AttributeError):
        return {}
    if meta.get("version") != CACHE_VERSION or meta.get("tile") != tile or meta.get("algo") != THUMB_ALGO:
        return {}
    step = tile * tile * 3
    ents = meta.get("entries", [])
    body = memoryview(blob)[nl + 1:]
    if len(body) != len(ents) * step:
        return {}
    out = {}
    for i, e in enumerate(ents):
        colour = tuple(e["c"]) if e.get("c") is not None else None
        out[e["k"]] = (colour, body[i * step:(i + 1) * step])  # views, no copies
    return out


def write_cache(path: str, tile: int, entries) -> None:
    meta = {
        "version": CACHE_VERSION,
        "tile": tile,
        "algo": THUMB_ALGO,
        "entries": [{"k": k, "c": list(c) if c is not None else None} for k, c, _ in entries],
    }
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(json.dumps(meta, separators=(",", ":")).encode("utf-8") + b"\n")
        for _, _, raw in entries:
            f.write(raw)
    os.replace(tmp, path)


def load_tiles(pool, pool_path, tile, rebuild=False):
    """Return (raws, colours, paths, stats) for every usable pool item.

    Thumbnails come from the per-tile cache when the item's SHA-256 is present.
    Missing items are decoded once and the cache file is rewritten.
    Unreadable images are recorded as bad entries and dropped from the result.
    """
    cpath = cache_path(pool_path, tile)
    cached = {} if rebuild else read_cache(cpath, tile)
    step = tile * tile * 3
    entries = []  # (key, colour_or_None, raw) in pool order
    hit = miss = 0
    for item in pool:
        key = item["sha256"]
        if key in cached:
            hit += 1
            colour, raw = cached[key]
            entries.append((key, colour, raw))
            continue
        miss += 1
        try:
            thumb = thumbnail(item["path"], tile)
            colour = tuple(int(v) for v in thumb.resize((1, 1), Image.BOX).getpixel((0, 0)))
            raw = thumb.tobytes()
        except Exception:
            colour, raw = None, bytes(step)
        entries.append((key, colour, raw))

    written = False
    if miss or len(cached) != len(pool):
        try:
            write_cache(cpath, tile, entries)
            written = True
        except OSError as exc:
            print(f"warning: could not write tile cache {cpath}: {exc}", file=sys.stderr)

    raws, colours, paths = [], [], []
    for item, (_, colour, raw) in zip(pool, entries):
        if colour is None:
            continue
        raws.append(raw)
        colours.append(colour)
        paths.append(item["path"])
    return raws, colours, paths, {"cache_file": cpath, "hit": hit, "miss": miss, "written": written}


# ---------------------------------------------------------------------------
# Colour matching
# ---------------------------------------------------------------------------

def _neighbour_tiles(assigned, r, c):
    out = []
    for nb in ((r, c - 1), (r, c + 1), (r - 1, c), (r + 1, c)):
        j = assigned.get(nb)
        if j is not None:
            out.append(j)
    return out


def assign_cells(order, targets, colours, reuse_penalty):
    """Greedy assignment in the given visiting order.

    cost(i) = dist^2(colour_i, target) + reuse_penalty * 1000 * uses_i
              (+ NEIGHBOUR_PENALTY if tile i is already a 4-neighbour's tile)
    Returns (assigned {(r, c): tile_index}, usage list).
    """
    n = len(colours)
    pen = reuse_penalty * 1000.0
    assigned = {}

    if np is not None:
        C = np.asarray(colours, dtype=np.float64)
        Cn = np.einsum("ij,ij->i", C, C)
        use = np.zeros(n, dtype=np.float64)
        for r, c in order:
            t = np.asarray(targets[(r, c)], dtype=np.float64)
            cost = Cn - 2.0 * (C @ t) + float(t @ t) + pen * use
            for j in _neighbour_tiles(assigned, r, c):
                cost[j] += NEIGHBOUR_PENALTY
            i = int(np.argmin(cost))
            use[i] += 1.0
            assigned[(r, c)] = i
        return assigned, [int(u) for u in use]

    # stdlib fallback: exact branch-and-bound over 64-step colour buckets.
    step = 64
    buckets = {}
    for i, (cr, cg, cb) in enumerate(colours):
        buckets.setdefault((cr // step, cg // step, cb // step), []).append(i)
    bucket_items = []
    for key, members in buckets.items():
        lo = [k * step for k in key]
        hi = [v + step - 1 for v in lo]
        bucket_items.append((lo, hi, members))

    usage = [0] * n
    for r, c in order:
        target = targets[(r, c)]
        cand = []
        for lo, hi, members in bucket_items:
            bound = 0
            for ax in range(3):
                v = target[ax]
                d = lo[ax] - v if v < lo[ax] else (v - hi[ax] if v > hi[ax] else 0)
                bound += d * d
            cand.append((bound, members))
        cand.sort(key=lambda x: x[0])
        nbs = set(_neighbour_tiles(assigned, r, c))
        tr, tg, tb = target
        best_i, best_cost = None, None
        for bound, members in cand:
            if best_cost is not None and bound >= best_cost:
                break
            for i in members:
                cr, cg, cb = colours[i]
                cost = (cr - tr) ** 2 + (cg - tg) ** 2 + (cb - tb) ** 2 + pen * usage[i]
                if i in nbs:
                    cost += NEIGHBOUR_PENALTY
                if best_cost is None or cost < best_cost:
                    best_i, best_cost = i, cost
        usage[best_i] += 1
        assigned[(r, c)] = best_i
    return assigned, usage


def row_luma_check(final, big, bands=8):
    """Per-row mean luminance of output minus source; band means expose stripes."""
    out = list(final.convert("L").resize((1, final.height), Image.BOX).getdata())
    src = list(big.convert("L").resize((1, big.height), Image.BOX).getdata())
    diffs = [o - s for o, s in zip(out, src)]
    n = len(diffs)
    band_means = []
    for b in range(bands):
        seg = diffs[b * n // bands:(b + 1) * n // bands]
        band_means.append(round(sum(seg) / len(seg), 2) if seg else 0.0)
    return {
        "row_mean_abs_dev": round(sum(abs(d) for d in diffs) / n, 2),
        "row_max_abs_dev": max(abs(d) for d in diffs),
        "band_mean_out_minus_src": band_means,
    }


def cmd_mosaic(args) -> int:
    t_start = time.perf_counter()
    pool_path = os.path.expanduser(args.pool)
    with open(pool_path, encoding="utf-8") as f:
        pool = json.load(f)
    src = Image.open(os.path.expanduser(args.source)).convert("RGB")
    if args.crop:
        x, y, w, h = [int(v) for v in args.crop.split(",")]
        src = src.crop((x, y, x + w, y + h))

    scale = args.long / max(src.size)
    W = max(args.tile, round(src.width * scale) // args.tile * args.tile)
    H = max(args.tile, round(src.height * scale) // args.tile * args.tile)
    cols, rows = W // args.tile, H // args.tile

    cell_colours = src.resize((cols, rows), Image.BOX)  # mean colour per cell
    big = src.resize((W, H), Image.LANCZOS)

    t0 = time.perf_counter()
    raws, colours, paths, cstats = load_tiles(pool, pool_path, args.tile, rebuild=args.rebuild_cache)
    t_cache = time.perf_counter() - t0
    if not colours:
        print("no usable tiles", file=sys.stderr)
        return 1
    print(f"tiles usable: {len(colours)}; grid {cols}x{rows}; canvas {W}x{H}; "
          f"cache hit {cstats['hit']} / miss {cstats['miss']}; cache {t_cache:.2f}s", file=sys.stderr)

    # Visit cells in seeded random order so the pool is not exhausted row by row.
    rng = random.Random(args.seed)
    order = [(r, c) for r in range(rows) for c in range(cols)]
    rng.shuffle(order)
    targets = {(r, c): cell_colours.getpixel((c, r)) for r, c in order}

    t0 = time.perf_counter()
    assigned, usage = assign_cells(order, targets, colours, args.reuse_penalty)
    t_match = time.perf_counter() - t0

    t0 = time.perf_counter()
    T = args.tile
    canvas = Image.new("RGB", (W, H))
    for (r, c), i in assigned.items():
        tile_img = Image.frombytes("RGB", (T, T), raws[i])
        tinted = Image.blend(tile_img, Image.new("RGB", (T, T), targets[(r, c)]), args.tint)
        canvas.paste(tinted, (c * T, r * T))
    final = Image.blend(canvas, big, args.global_alpha)
    out_path = os.path.expanduser(args.out)
    final.save(out_path, "PNG", optimize=True)
    t_compose = time.perf_counter() - t0

    stats = {
        "output": out_path,
        "size": [W, H],
        "cells": cols * rows,
        "tiles_pool": len(colours),
        "distinct_tiles_used": sum(1 for u in usage if u),
        "max_reuse_of_one_tile": max(usage),
        "tint": args.tint,
        "global_alpha": args.global_alpha,
        "reuse_penalty": args.reuse_penalty,
        "seed": args.seed,
        "matcher": "numpy" if np is not None else "stdlib-bucket",
        "cache": cstats,
        "timing_s": {
            "cache": round(t_cache, 2),
            "match": round(t_match, 2),
            "compose": round(t_compose, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
        "row_luma": row_luma_check(final, big),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="build pool.json from a folder of images")
    e.add_argument("--root", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--exclude", action="append", metavar="GLOB",
                   help="relative-path glob to leave out (repeatable), e.g. 'screenshots/*'")
    e.add_argument("--min-width", type=int, default=200,
                   help="skip images whose shorter side is below this (default 200)")

    m = sub.add_parser("mosaic", help="build a still mosaic")
    m.add_argument("--source", required=True)
    m.add_argument("--pool", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--crop", default=None, help="x,y,w,h crop of the source")
    m.add_argument("--long", type=int, default=2400, help="long side of the output in px")
    m.add_argument("--tile", type=int, default=48, help="cell and thumbnail size in px (default 48)")
    m.add_argument("--tint", type=float, default=0.25)
    m.add_argument("--global-alpha", type=float, default=0.08)
    m.add_argument("--reuse-penalty", type=float, default=2.0)
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--rebuild-cache", action="store_true")

    args = p.parse_args()
    if args.cmd == "extract":
        return cmd_extract(args)
    return cmd_mosaic(args)


if __name__ == "__main__":
    sys.exit(main())
