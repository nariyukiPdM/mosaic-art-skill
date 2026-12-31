#!/usr/bin/env python3
"""Mosaic "zoom-in" video: the target image resolves from coarse tiles to fine tiles.

Bundled with the mosaic-art skill (generalised from the v5 render script; no
hard-coded paths). Needs numpy, Pillow and an ffmpeg binary on PATH.

Method, per frame w (cell width in output px, geometric from --max-cell to --min-cell):
  1. The target frame is the source centre-fitted to --size.
  2. The cell grid is CENTRED on the frame: the leftover pixels are split
     evenly on both sides, so no row or column is cut lopsided.
  3. Each cell's mean colour comes from a summed-area table.
  4. Each cell gets the pool tile whose mean colour is nearest (5-bit colour
     bins, looked up once per bin).
  5. The tile's pixels are shifted by the cell's residual colour error, so the
     average colour of each rendered cell matches the target.
  6. The atlas (cells of --tile px) is cropped and scaled so that each cell
     shows as w output pixels.
The sequence is --steps frames of the sweep followed by --hold frames at the
finest cell width (the last frames are a still).

Example (1280x720, 30 fps, 270-step sweep plus 3 s hold):
  python3 render_video.py --source eyecatch.png --pool OUT/pool.json \
      --out OUT/mosaic_zoom.mp4 --tile 48 --steps 270 --hold 90
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageOps

from build_mosaic import load_tiles

CHUNK = 8192  # cells per correction chunk: bounds peak memory per frame


def parse_size(text: str):
    w, h = text.lower().split("x")
    return int(w), int(h)


def build_frame_renderer(source_img, tiles, palette, norm, lut, size, tile):
    """Return render(cell_width) -> PIL.Image of the given output size."""
    T = tile
    W, H = size
    arr = np.asarray(source_img, dtype=np.int32)
    # summed-area table with a zero row/column in front
    integral = np.pad(arr.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))

    def grid_edges(n, width):
        k = int(np.ceil(n / width))
        offset = (k * width - n) / 2.0          # centre the grid on the frame
        pts = np.arange(-1, k + 2) * width - offset
        return np.unique(np.clip(np.round(pts).astype(int), 0, n))

    def render(width):
        x = grid_edges(W, width)
        y = grid_edges(H, width)
        grid = integral[y[:, None], x]
        sums = np.diff(np.diff(grid, axis=0), axis=1)
        area = (np.diff(y)[:, None] * np.diff(x))[..., None]
        target = sums // area                       # (rows, cols, 3) integer means
        keys = (target >> 3) @ np.array([1024, 32, 1])
        missing = np.unique(keys[lut[keys] < 0])
        for i in range(0, len(missing), 128):
            k = missing[i:i + 128]
            rgb = ((k[:, None] >> np.array([10, 5, 0])) & 31).astype(np.float32) * 8 + 3.5
            dist = (-2 * rgb) @ palette.T + norm
            lut[k] = dist.argmin(1)
        ids = lut[keys]
        rows, cols = ids.shape
        ids_flat = ids.ravel()
        tgt_flat = target.reshape(-1, 3)

        cells = np.empty((ids_flat.size, T, T, 3), np.uint8)
        for s in range(0, ids_flat.size, CHUNK):
            idx = ids_flat[s:s + CHUNK]
            p = tiles[idx].astype(np.int16)
            p += (tgt_flat[s:s + CHUNK] - palette[idx]).astype(np.int16)[:, None, None, :]
            cells[s:s + CHUNK] = p.clip(0, 255).astype(np.uint8)
        atlas = (cells.reshape(rows, cols, T, T, 3)
                 .transpose(0, 2, 1, 3, 4)
                 .reshape(rows * T, cols * T, 3))
        del cells
        atlas_img = Image.fromarray(atlas)
        # crop the atlas to the part that covers the frame, then scale to frame size
        box = (0, 0, min(W * T / width, atlas_img.width), min(H * T / width, atlas_img.height))
        return atlas_img.resize((W, H), Image.Resampling.BILINEAR, box=box)

    return render


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--pool", required=True, help="pool.json from build_mosaic.py extract")
    ap.add_argument("--out", required=True, help="output .mp4")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--tile", type=int, default=48,
                    help="thumbnail size in px. Keep >= 48: smaller tiles cannot be read mid-sweep. "
                         "96 is out of memory on a 7-8 GiB machine.")
    ap.add_argument("--steps", type=int, default=270, help="frames in the zoom sweep")
    ap.add_argument("--hold", type=int, default=90, help="still frames at the finest cell size")
    ap.add_argument("--max-cell", type=float, default=256.0)
    ap.add_argument("--min-cell", type=float, default=4.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=15)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    size = parse_size(args.size)
    src_path = os.path.expanduser(args.source)
    out = os.path.abspath(os.path.expanduser(args.out))
    pool_path = os.path.expanduser(args.pool)

    with open(pool_path, encoding="utf-8") as f:
        pool = json.load(f)
    raws, colours, _, cstats = load_tiles(pool, pool_path, args.tile)
    if not colours:
        print("no usable tiles", file=sys.stderr)
        return 1
    tiles = np.frombuffer(b"".join(raws), np.uint8).reshape(-1, args.tile, args.tile, 3)
    del raws
    palette = np.array(colours, np.float32)
    norm = (palette ** 2).sum(axis=1)
    lut = np.full(32768, -1, np.int32)  # one slot per 5-bit RGB bin

    source = ImageOps.fit(Image.open(src_path).convert("RGB"), size, method=Image.Resampling.LANCZOS)
    render = build_frame_renderer(source, tiles, palette, norm, lut, size, args.tile)

    widths = np.geomspace(args.max_cell, args.min_cell, args.steps)
    tmp = out + ".tmp.mp4"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{size[0]}x{size[1]}", "-r", str(args.fps), "-i", "-",
           "-c:v", "libx264", "-threads", str(args.threads), "-preset", "veryfast",
           "-crf", str(args.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for w in widths:
                proc.stdin.write(render(float(w)).tobytes())
            last = render(float(args.min_cell)).tobytes()
            for _ in range(args.hold):
                proc.stdin.write(last)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg encoding failed")
    os.replace(tmp, out)
    frames = args.steps + args.hold
    print(json.dumps({
        "output": out,
        "tiles": len(colours),
        "frames": frames,
        "seconds": round(frames / args.fps, 2),
        "cache": cstats,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
