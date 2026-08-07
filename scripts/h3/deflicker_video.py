#!/usr/bin/env python3
"""H3 v18 P4 — pixel-domain post-decode temporal de-flicker.

Standalone, opt-in post-process: reads a decoded mp4, removes the period-5
VAE-clip-boundary luminance flicker, writes a de-flickered mp4. The VAE / DiT
pipeline is NOT touched, so there is zero OOD risk (unlike latent-domain
de-flicker, P3, which made pixel flicker 17x worse).

Method (default L, the P4 winner):
  Correct only the LOW-spatial-frequency illumination. Per frame compute a
  heavily-blurred illumination map I[t] (sigma_s px), temporally low-pass it
  (Gaussian sigma_t frames) to get I_target[t] which keeps genuine slow
  illumination drift but drops the fast phase-locked clip-seam ripple, then
  apply the smooth multiplicative correction map I_target/I to the frame.
  Because the correction is spatially smooth and multiplicative, texture,
  sharpness and real motion (mouth/head) are preserved; only exposure is
  equalized.

  method="G" is the cheaper global-scalar variant (per-frame single gain);
  it flattens the *global* luma metric but leaves face-local flicker.

P4 result on baseline.mp4 (L, sigma_t=2.5, alpha=1.0):
  frame-luma 2nd-diff std (ffmpeg signalstats) 0.692 -> 0.197 (-71%)
  max|dLuma| 3.13 -> 1.51;  sharpness (LapVar) 79.7 -> 79.8 (no blur)
  texture-motion f2f preserved (<0.2%);  mouth-ROI motion corr 0.95.

Usage:
  python deflicker_video.py in.mp4 out.mp4
  python deflicker_video.py in.mp4 out.mp4 --method L --alpha 1.0 --sigma-t 2.5 --sigma-s 40
"""
import argparse, os, subprocess, tempfile
import cv2, numpy as np


def load_frames(mp4):
    cap = cv2.VideoCapture(mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(fr).astype(np.float64), fps


def luma(fr):
    return fr[..., 0] * 0.299 + fr[..., 1] * 0.587 + fr[..., 2] * 0.114


def tsmooth_gauss(x, sigma):
    """Temporal Gaussian low-pass along axis 0 (reflect-padded)."""
    r = max(1, int(round(3 * sigma)))
    xs = np.arange(-r, r + 1)
    k = np.exp(-(xs ** 2) / (2 * sigma * sigma)); k /= k.sum()
    T = x.shape[0]
    xp = np.concatenate([x[1:r + 1][::-1], x, x[-r - 1:-1][::-1]], axis=0)
    return np.stack([np.tensordot(k, xp[i:i + 2 * r + 1], axes=(0, 0)) for i in range(T)], 0)


def deflicker(fr, method="L", alpha=1.0, sigma_t=2.5, sigma_s=40.0):
    Y = luma(fr); T = fr.shape[0]
    if method == "G":
        L = Y.mean(axis=(1, 2))
        Lt = tsmooth_gauss(L, sigma_t)
        gain = 1.0 + alpha * (Lt / np.maximum(L, 1e-6) - 1.0)
        out = fr * gain[:, None, None, None]
    elif method == "L":
        I = np.stack([cv2.GaussianBlur(Y[t], (0, 0), sigma_s) for t in range(T)], 0)
        It = tsmooth_gauss(I, sigma_t)
        gmap = 1.0 + alpha * (It / np.maximum(I, 1e-6) - 1.0)
        out = fr * gmap[..., None]
    else:
        raise ValueError(f"unknown method {method}")
    return np.clip(out, 0, 255)


def write_mp4(frames, path, fps, crf=14, audio_source=None):
    """Write frames as an mp4. If ``audio_source`` (path to an mp4 with audio)
    is provided, mux the audio track from that file onto the new video, so a
    post-processed video keeps its original synced audio."""
    with tempfile.TemporaryDirectory() as td:
        for t in range(frames.shape[0]):
            bgr = cv2.cvtColor(frames[t].astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(f"{td}/f{t:05d}.png", bgr)
        T = int(frames.shape[0])
        cmd = ["ffmpeg", "-y",
               "-framerate", f"{fps}", "-i", f"{td}/f%05d.png"]
        if audio_source is not None:
            # Mirror sample_phase89b._run_ffmpeg's fix (v15 bugfix #6): NEVER
            # use -shortest here -- H3's audio VAE emits waveforms a few
            # samples shy of T/fps, which trims the last video frame. Pin
            # -frames:v to T and pad audio with silence via apad.
            cmd += ["-i", str(audio_source),
                    "-map", "0:v:0", "-map", "1:a:0?",
                    "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    "-frames:v", str(T),
                    "-c:a", "aac", "-b:a", "128k", "-af", "apad", path]
        else:
            cmd += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    "-frames:v", str(T), path]
        subprocess.run(cmd, check=True, capture_output=True)


def deflicker_mp4(input_path, output_path,
                  method: str = "L",
                  alpha: float = 1.0,
                  sigma_t: float = 2.5,
                  sigma_s: float = 40.0,
                  crf: int = 14,
                  keep_audio: bool = True,
                  verbose: bool = True):
    """Programmatic entry-point mirroring the CLI.

    Reads ``input_path`` (mp4), runs the pixel-domain de-flicker with the given
    params, writes ``output_path``. When ``keep_audio`` is True the original
    audio track (if any) is muxed onto the de-flickered video via ffmpeg.

    Returns a dict of before/after metrics::

        {"luma2diff_before": float, "luma2diff_after": float,
         "reduction_pct": float, "n_frames": int, "fps": float}

    Callable from sample drivers, notebooks, or the CLI wrapper below.
    """
    input_path = str(input_path)
    output_path = str(output_path)
    fr, fps = load_frames(input_path)
    out = deflicker(fr, method=method, alpha=alpha,
                    sigma_t=sigma_t, sigma_s=sigma_s)
    audio_src = input_path if keep_audio else None
    write_mp4(out, output_path, fps, crf=crf, audio_source=audio_src)

    L0 = luma(fr).mean(axis=(1, 2))
    L1 = luma(out).mean(axis=(1, 2))
    f0 = float(np.std(np.diff(L0, 2)))
    f1 = float(np.std(np.diff(L1, 2)))
    stats = {
        "method": method, "alpha": alpha,
        "sigma_t": sigma_t, "sigma_s": sigma_s,
        "n_frames": int(fr.shape[0]), "fps": float(fps),
        "luma2diff_before": f0, "luma2diff_after": f1,
        "reduction_pct": (100.0 * (1.0 - f1 / f0)) if f0 > 0 else 0.0,
    }
    if verbose:
        print(f"[deflicker] {method} alpha={alpha} sigma_t={sigma_t} "
              f"sigma_s={sigma_s} -> {output_path}")
        print(f"[deflicker] frame-luma 2nd-diff std (numpy YAVG): "
              f"{f0:.4f} -> {f1:.4f} ({stats['reduction_pct']:.0f}% reduction)")
    return stats


def main():
    ap = argparse.ArgumentParser(description="H3 v18 P4 pixel-domain de-flicker")
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--method", choices=["L", "G"], default="L")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--sigma-t", type=float, default=2.5, help="temporal Gaussian sigma (frames)")
    ap.add_argument("--sigma-s", type=float, default=40.0, help="spatial illumination blur sigma (px), method L")
    ap.add_argument("--crf", type=int, default=14)
    args = ap.parse_args()

    fr, fps = load_frames(args.input)
    out = deflicker(fr, args.method, args.alpha, args.sigma_t, args.sigma_s)
    write_mp4(out, args.output, fps, args.crf)

    L0 = luma(fr).mean(axis=(1, 2)); L1 = luma(out).mean(axis=(1, 2))
    f0, f1 = np.std(np.diff(L0, 2)), np.std(np.diff(L1, 2))
    print(f"[deflicker] {args.method} alpha={args.alpha} sigma_t={args.sigma_t} "
          f"sigma_s={args.sigma_s} -> {args.output}")
    print(f"[deflicker] frame-luma 2nd-diff std (numpy YAVG): {f0:.4f} -> {f1:.4f} "
          f"({100*(1-f1/f0):.0f}% reduction)")


if __name__ == "__main__":
    main()
