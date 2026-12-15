#!/usr/bin/env python3
"""Convert one .mp4 to a .gif, or two .mp4s to a side-by-side .gif (ffmpeg, palette-optimised).

Usage:
    python mp4_to_gif.py input.mp4                       # -> input.gif next to it
    python mp4_to_gif.py input.mp4 -o out.gif --width 256 --fps 12
    python mp4_to_gif.py input.mp4 --start 5 --duration 10
    python mp4_to_gif.py left.mp4 right.mp4 -o both.gif  # side by side

With two inputs, both are resampled to the same fps and fitted (aspect kept,
white padding) into the same panel size: --width wide, height from the first
input's aspect ratio. The gif runs as long as the longer clip (the shorter one
holds its last frame) unless --shortest is given.

Requires only ffmpeg/ffprobe on PATH (brew install ffmpeg).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys


def _probe_size(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", path],
        check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    return s["width"], s["height"]


def _even(x):
    return max(2, int(round(x / 2)) * 2)


def mp4_to_gif(srcs, dst=None, width=256, fps=12, start=None, duration=None,
               loop=0, colors=256, dither="sierra2_4a", shortest=False):
    if isinstance(srcs, str):
        srcs = [srcs]
    if not 1 <= len(srcs) <= 2:
        sys.exit("give one or two input videos")
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found on PATH (brew install ffmpeg)")
    for s in srcs:
        if not os.path.isfile(s):
            sys.exit(f"input not found: {s}")
    if dst is None:
        stem = os.path.splitext(srcs[0])[0]
        if len(srcs) == 2:
            stem += "__" + os.path.splitext(os.path.basename(srcs[1]))[0]
        dst = stem + ".gif"

    trim = []
    if start is not None:
        trim += ["-ss", str(start)]
    if duration is not None:
        trim += ["-t", str(duration)]
    inputs = []
    for s in srcs:
        inputs += [*trim, "-i", s]

    w0, h0 = _probe_size(srcs[0])
    W = _even(width) if width and width > 0 else _even(w0)
    H = _even(W * h0 / w0)

    if len(srcs) == 1:
        video = f"[0:v]fps={fps},scale={W}:{H}:flags=lanczos[v]"
    else:
        panels = [
            f"[{i}:v]fps={fps},scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=white,setsar=1[p{i}]"
            for i in range(2)]
        video = ";".join(panels) + f";[p0][p1]hstack=inputs=2:shortest={int(shortest)}[v]"
    # split -> palettegen -> paletteuse in one pass, no temp palette file
    graph = (f"{video};[v]split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
             f"[b][p]paletteuse=dither={dither}:diff_mode=rectangle")
    cmd = ["ffmpeg", "-v", "error", "-y", *inputs,
           "-filter_complex", graph, "-loop", str(loop), dst]
    subprocess.run(cmd, check=True)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="one .mp4, or two for side by side")
    ap.add_argument("-o", "--output", help="output .gif (default: derived from input name(s))")
    ap.add_argument("--width", type=int, default=256,
                    help="width px of each panel, height keeps the first input's aspect; "
                         "0 = first input's original width (default 256)")
    ap.add_argument("--fps", type=float, default=12, help="output frame rate (default 12)")
    ap.add_argument("--start", type=float, help="start time in seconds (applied to every input)")
    ap.add_argument("--duration", type=float, help="clip length in seconds (every input)")
    ap.add_argument("--shortest", action="store_true",
                    help="side by side: stop when the shorter clip ends")
    ap.add_argument("--loop", type=int, default=0, help="0 = loop forever, -1 = play once")
    ap.add_argument("--colors", type=int, default=256, help="palette size 2-256 (default 256)")
    ap.add_argument("--dither", default="sierra2_4a",
                    help="paletteuse dither: sierra2_4a, bayer, floyd_steinberg, none")
    a = ap.parse_args()
    if len(a.inputs) > 2:
        ap.error("give one or two input videos")
    out = mp4_to_gif(a.inputs, a.output, a.width, a.fps, a.start, a.duration,
                     a.loop, a.colors, a.dither, a.shortest)
    print(f"{out}  ({os.path.getsize(out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
