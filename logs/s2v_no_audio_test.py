"""Test S2V with audio_input=None to isolate whether audio path breaks things."""
import sys
sys.path.insert(0, "/Users/kaede/mlx-video")

import mlx.core as mx
import numpy as np
from pathlib import Path
from PIL import Image

from mlx_video.models.wan_2.config import WanModelConfig
from mlx_video.models.wan_2.generate import (
    load_t5_encoder, encode_text, load_vae_encoder, load_vae_decoder,
    preprocess_image, save_video, load_wan_model,
)
from mlx_video.models.wan_2.scheduler import FlowUniPCScheduler

MODEL_DIR = Path("/Users/kaede/mlx-video/mlx-models/Wan2.2-S2V-14B-MLX")
IMG = "/Users/kaede/movie/wang_wenchin/output/willy_portrait.png"
OUT = "/Users/kaede/movie/wang_wenchin/output/willy_wan_s2v_no_audio.mp4"

config = WanModelConfig.wan22_s2v_14b()
mx.random.seed(42)

WIDTH, HEIGHT, NUM_FRAMES, STEPS = 512, 288, 25, 20
prompt = "A doctor at a desk speaking to camera, medium shot"

# --- text ---
t5 = load_t5_encoder(MODEL_DIR / "t5_encoder.safetensors", config)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("google/umt5-xxl")
ctx = encode_text(t5, tok, prompt, config.text_len)
ctx_null = encode_text(t5, tok, config.sample_neg_prompt, config.text_len)
del t5
import gc; gc.collect(); mx.clear_cache()

# --- ref image ---
img_t = preprocess_image(IMG, WIDTH, HEIGHT)
img_t = mx.transpose(img_t, (0, 4, 1, 2, 3))
vae_enc = load_vae_encoder(MODEL_DIR / "vae.safetensors", config)
z_ref = vae_enc.encode(img_t)[0]
del vae_enc; gc.collect(); mx.clear_cache()

# --- model ---
model = load_wan_model(MODEL_DIR / "model.safetensors", config, None)
ctx_emb = model.embed_text([ctx, ctx_null])
ctx_cfg = mx.concatenate([ctx_emb[0:1], ctx_emb[1:2]], axis=0)
cross_kv = model.prepare_cross_kv(ctx_cfg)

f_grid = (NUM_FRAMES - 1) // 4 + 1
h_grid = HEIGHT // 8 // 2
w_grid = WIDTH // 8 // 2
rope_cs = model.prepare_rope([(f_grid, h_grid, w_grid)] * 2)

target_shape = (16, f_grid, HEIGHT // 8, WIDTH // 8)
seq_len = f_grid * h_grid * w_grid

sched = FlowUniPCScheduler(num_train_timesteps=config.num_train_timesteps)
sched.set_timesteps(STEPS, shift=config.sample_shift)
latents = mx.random.normal(target_shape)
ts_list = sched.timesteps.tolist()

print(f"target_shape={target_shape} seq_len={seq_len}")

for i in range(STEPS):
    tv = ts_list[i]
    t_batch = mx.array([tv, tv])
    preds = model(
        [latents, latents],
        t=t_batch,
        context=ctx_cfg,
        seq_len=seq_len,
        audio_input=None,        # ← NO AUDIO
        ref_image_latent=z_ref,
        motion_history_latent=None,
        cross_kv_caches=cross_kv,
        rope_cos_sin=rope_cs,
    )
    np_cond, np_uncond = preds[0], preds[1]
    gs = 4.5
    noise_pred = np_uncond + gs * (np_cond - np_uncond)
    latents = sched.step(noise_pred[None], tv, latents[None]).squeeze(0)
    mx.eval(latents)
    if i % 5 == 0:
        print(f"step {i} tv={tv:.1f}  latents mean={float(latents.mean()):.4f} std={float(latents.std()):.4f}")

del model, cross_kv; gc.collect(); mx.clear_cache()

vae = load_vae_decoder(MODEL_DIR / "vae.safetensors", config)
video = vae.decode(latents[None])
mx.eval(video)
video = np.array(video[0])
video = np.clip((video + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
video = video.transpose(1, 2, 3, 0)
save_video(video, OUT, fps=config.sample_fps)
print(f"saved {OUT}")
