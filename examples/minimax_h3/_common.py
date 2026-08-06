"""Shared helpers for MiniMax H3 MLX examples.

Every ``example_*.py`` in this directory imports from here so scripts stay
self-documenting and short. Nothing here is H3-specific beyond the pipeline
loader path.
"""

from __future__ import annotations

import gc
import resource as _resource
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent  # ~/mlx-video

DEFAULT_ENCODER = REPO / "mlx-models" / "H3-TextEncoder-MLX-bf16"
DEFAULT_DIT_ROOT = REPO / "mlx-models" / "MiniMaxH3-Ref2VA-MLX-Q4"


def log(msg: str) -> None:
    print(f"[h3-example {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_rss_gb() -> float:
    return _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / 1024**3


def encode_prompt(
    prompt: str,
    encoder_path: Path = DEFAULT_ENCODER,
    has_ref_image: bool = True,
    has_ref_audio: bool = True,
) -> np.ndarray:
    """Stage-1: load the 51 GB Qwen3-VL bridge, encode, free it."""

    from mlx_video.models.minimax_h3.text_encoder_bridge import H3TextEncoderBridge
    import mlx.core as mx

    log(f"loading text encoder from {encoder_path}")
    t0 = time.time()
    enc = H3TextEncoderBridge(model_path=str(encoder_path))
    log(f"  loaded in {time.time()-t0:.1f}s, peak_rss={peak_rss_gb():.2f} GB")

    log(f"encoding prompt (has_image={has_ref_image}, has_audio={has_ref_audio})")
    t0 = time.time()
    ctx = enc.encode(prompt, has_ref_image=has_ref_image, has_ref_audio=has_ref_audio)
    mx.eval(ctx)
    log(f"  context {ctx.shape} in {time.time()-t0:.2f}s")

    ctx_np = np.asarray(ctx)

    del enc, ctx
    gc.collect()
    try:
        mx.clear_cache()
    except AttributeError:
        pass
    log(f"encoder released, peak_rss={peak_rss_gb():.2f} GB")

    return ctx_np


def encode_ref_image(pipeline, path: Path, width: int, height: int):
    from PIL import Image
    import mlx.core as mx

    img = Image.open(path).convert("RGB").resize((width, height), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr * 2.0 - 1.0).transpose(2, 0, 1)[None, :, None, :, :]
    ref_x = mx.array(arr)
    lat = pipeline.video_vae.encode(ref_x)
    log(f"ref image latent {lat.shape}")
    return lat


def encode_ref_audio(pipeline, path: Path):
    import mlx.core as mx
    from math import gcd

    try:
        import soundfile as sf
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except (ImportError, RuntimeError):
        from scipy.io import wavfile
        sr, wav = wavfile.read(path)
    vae_sr = int(getattr(pipeline.audio_vae, "sample_rate", 32000))

    if wav.dtype == np.int16:
        wav = wav.astype(np.float32) / 32768.0
    elif wav.dtype == np.int32:
        wav = wav.astype(np.float32) / 2147483648.0
    else:
        wav = wav.astype(np.float32)

    if sr != vae_sr:
        from scipy.signal import resample_poly
        g = gcd(sr, vae_sr)
        wav = resample_poly(wav, vae_sr // g, sr // g, axis=0)
        log(f"resampled {sr}Hz -> {vae_sr}Hz ({wav.shape[0]} samples)")

    if wav.ndim == 1:
        wav = np.stack([wav, wav], axis=-1)

    wav_mx = mx.array(wav.T[None, ...])
    lat = pipeline.audio_vae.encode(wav_mx)
    log(f"ref audio latent {lat.shape}")
    return lat


def mux_mp4(video_rgb: np.ndarray, audio_stereo: np.ndarray,
            out_path: Path, fps: int = 24, sample_rate: int = 32000) -> None:
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    T, H, W, C = video_rgb.shape
    assert C == 3 and audio_stereo.shape[0] == 2, (
        f"video shape={video_rgb.shape} audio shape={audio_stereo.shape}")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        raw_video = td / "video.raw"
        raw_audio = td / "audio.wav"
        raw_video.write_bytes(video_rgb.tobytes())
        audio_i = audio_stereo.T.astype(np.float32)
        audio_int16 = (np.clip(audio_i, -1.0, 1.0) * 32767).astype(np.int16)
        try:
            from scipy.io import wavfile
            wavfile.write(str(raw_audio), sample_rate, audio_int16)
        except ImportError:
            import wave
            with wave.open(str(raw_audio), "wb") as wf:
                wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sample_rate)
                wf.writeframes(audio_int16.tobytes())
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(fps), "-i", str(raw_video),
            "-i", str(raw_audio),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k", "-shortest",
            str(out_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_example(
    *,
    prompt: str,
    ref_image: Path,
    ref_audio: Path,
    output: Path,
    width: int = 384,
    height: int = 576,
    length: int = 33,
    num_steps: int = 30,
    seed: int = 0,
    encoder_path: Path = DEFAULT_ENCODER,
    dit_root: Path = DEFAULT_DIT_ROOT,
) -> dict:
    """Full end-to-end run for one example."""
    ref_image = Path(ref_image).expanduser()
    ref_audio = Path(ref_audio).expanduser()
    output = Path(output).expanduser()

    if not ref_image.exists():
        raise FileNotFoundError(ref_image)
    if not ref_audio.exists():
        raise FileNotFoundError(ref_audio)

    t_total = time.time()
    log(f"=== {output.name} ===")

    # ---- Stage 1: text encoder ----
    ctx_np = encode_prompt(prompt, encoder_path=encoder_path)

    # ---- Stage 2: DiT + VAEs ----
    from mlx_video.models.minimax_h3.pipeline import load_pipeline
    import mlx.core as mx

    log(f"loading pipeline from {dit_root}")
    t0 = time.time()
    pipe = load_pipeline(Path(dit_root).expanduser())
    log(f"  loaded in {time.time()-t0:.1f}s, peak_rss={peak_rss_gb():.2f} GB")

    ref_image_latent = encode_ref_image(pipe, ref_image, width, height)
    ref_audio_latent = encode_ref_audio(pipe, ref_audio)

    log(f"generate: {width}x{height}, {length} frames, {num_steps} steps")
    t0 = time.time()
    ctx_mx = mx.array(ctx_np).astype(mx.float32)
    video_np, audio_np, info = pipe.generate(
        prompt=prompt,
        width=width, height=height, length=length,
        num_steps=num_steps, seed=seed,
        ref_image_latent=ref_image_latent,
        ref_audio_latent=ref_audio_latent,
        verbose=True,
        context=ctx_mx,
    )
    gen_secs = time.time() - t0
    log(f"generate done in {gen_secs:.1f}s")

    mux_mp4(video_np, audio_np, output)
    total_secs = time.time() - t_total
    log(f"wrote {output} ({output.stat().st_size/1024:.1f} KB) "
        f"total={total_secs:.1f}s peak_rss={peak_rss_gb():.2f} GB")

    return {
        "output": str(output),
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": length,
        "num_steps": num_steps,
        "seed": seed,
        "gen_secs": gen_secs,
        "total_secs": total_secs,
        "peak_rss_gb": peak_rss_gb(),
        "info": info,
    }
