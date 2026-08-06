"""Diagnostic: run wav2vec2 + CausalAudioEncoder + inspect magnitudes."""
import sys
sys.path.insert(0, "/Users/kaede/mlx-video")

import mlx.core as mx
import numpy as np
from pathlib import Path

from mlx_video.models.wan_2.config import WanModelConfig
from mlx_video.models.wan_2.audio_encoder import extract_wav2vec_features
from mlx_video.models.wan_2.generate import load_wan_model

MODEL_DIR = Path("/Users/kaede/mlx-video/mlx-models/Wan2.2-S2V-14B-MLX")
AUDIO = "/Users/kaede/movie/wang_wenchin/output/silence.wav"

config = WanModelConfig.wan22_s2v_14b()
NUM_FRAMES = 25
t_latent = (NUM_FRAMES - 1) // 4 + 1
F_vid = t_latent  # patch_t=1

# wav2vec2 features
print("Extracting wav2vec2 features...")
feats = extract_wav2vec_features(AUDIO, num_video_frames=F_vid, num_audio_token=config.num_audio_token, model_name="/Users/kaede/mlx-video/checkpoints/Wan2.2-S2V-14B/wav2vec2-large-xlsr-53-english")
print(f"features shape: {feats.shape}")
print(f"features stats: min={float(feats.min()):.3f} max={float(feats.max()):.3f} mean={float(feats.mean()):.3f} std={float(feats.std()):.3f}")

# load model to get audio_encoder weights
print("Loading model (just to grab audio encoder)...")
model = load_wan_model(MODEL_DIR / "model.safetensors", config, None)
enc = model.casual_audio_encoder
print(f"encoder weights: shape={enc.weights.shape} min={float(enc.weights.min()):.3f} max={float(enc.weights.max()):.3f}")

# run encoder
out = enc(feats)
if isinstance(out, tuple):
    local, glob = out
    print(f"audio_emb LOCAL: shape={local.shape}")
    print(f"  min={float(local.min()):.3f} max={float(local.max()):.3f} mean={float(local.mean()):.3f} std={float(local.std()):.3f}")
    print(f"audio_emb GLOBAL: shape={glob.shape}")
    print(f"  min={float(glob.min()):.3f} max={float(glob.max()):.3f} mean={float(glob.mean()):.3f} std={float(glob.std()):.3f}")
else:
    print(f"audio_emb LOCAL only: shape={out.shape}")
    print(f"  min={float(out.min()):.3f} max={float(out.max()):.3f} mean={float(out.mean()):.3f} std={float(out.std()):.3f}")

# Also check enable_adain in config
print(f"config.enable_adain: {config.enable_adain}")
print(f"config.audio_inject_layers: {config.audio_inject_layers}")
print(f"model has audio_injector: {hasattr(model, 'audio_injector')}")
inj = model.audio_injector
print(f"injector enable_adain: {inj.enable_adain}")
print(f"injector has injector_adain_layers: {hasattr(inj, 'injector_adain_layers') and inj.injector_adain_layers is not None}")
