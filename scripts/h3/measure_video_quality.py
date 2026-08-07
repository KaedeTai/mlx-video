#!/usr/bin/env python3
"""H3 v19 A/B measurement: luma 2nd-diff std, LapVar sharpness, motion.

Reads one or more mp4s and prints a small table with the three metrics used
to gate the pixel-domain de-flicker post-process:

  * luma_2diff_std -- std of the 2nd finite difference of per-frame mean luma
    (BT.601 Y). This is the primary flicker metric; P4 target is >=60% drop.
  * lapvar        -- mean per-frame variance of Laplacian (sharpness proxy);
    guardrail is <2% drop (any bigger drop means the corrector blurred).
  * motion        -- mean absolute inter-frame pixel diff on the RGB frames
    (0-255 scale); confirms real motion is preserved.

Usage:
  python measure_video_quality.py a.mp4 b.mp4 [more.mp4 ...]

Prints one row per mp4 and an OFF->ON delta if exactly two files are given.
"""
from __future__ import annotations
import sys
import cv2
import numpy as np


def load_frames_rgb(path: str) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames)  # uint8 (T,H,W,3)


def luma_bt601(fr: np.ndarray) -> np.ndarray:
    f = fr.astype(np.float64)
    return f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114


def luma_2diff_std(fr: np.ndarray) -> float:
    L = luma_bt601(fr).mean(axis=(1, 2))
    return float(np.std(np.diff(L, 2)))


def lapvar_mean(fr: np.ndarray) -> float:
    Y = luma_bt601(fr).astype(np.float32)
    vs = [cv2.Laplacian(Y[t], cv2.CV_32F).var() for t in range(Y.shape[0])]
    return float(np.mean(vs))


def motion_mean_abs_diff(fr: np.ndarray) -> float:
    f = fr.astype(np.float64)
    d = np.abs(np.diff(f, axis=0))
    return float(d.mean())


def measure(path: str) -> dict:
    fr = load_frames_rgb(path)
    return {
        "path": path,
        "n_frames": int(fr.shape[0]),
        "hw": (int(fr.shape[1]), int(fr.shape[2])),
        "luma_2diff_std": luma_2diff_std(fr),
        "lapvar": lapvar_mean(fr),
        "motion_mad": motion_mean_abs_diff(fr),
    }


def _fmt_row(name: str, m: dict) -> str:
    return (f"{name:20s}  frames={m['n_frames']:3d}  {m['hw'][0]}x{m['hw'][1]}  "
            f"luma2d={m['luma_2diff_std']:7.4f}  lapvar={m['lapvar']:8.3f}  "
            f"motion={m['motion_mad']:6.3f}")


def main():
    paths = sys.argv[1:]
    if not paths:
        print(__doc__); sys.exit(1)
    ms = [measure(p) for p in paths]
    print("=" * 90)
    for p, m in zip(paths, ms):
        print(_fmt_row(p.rsplit("/", 1)[-1], m))
    if len(ms) == 2:
        a, b = ms
        def pct(a, b):
            return (b - a) / a * 100.0 if a else float("nan")
        print("-" * 90)
        print(f"deltas OFF->ON: "
              f"luma2d {pct(a['luma_2diff_std'], b['luma_2diff_std']):+6.2f}% "
              f"(target <= -60%),  "
              f"lapvar {pct(a['lapvar'], b['lapvar']):+6.2f}% "
              f"(target > -2%),  "
              f"motion {pct(a['motion_mad'], b['motion_mad']):+6.2f}% "
              f"(target ~0%)")
    print("=" * 90)


if __name__ == "__main__":
    main()
