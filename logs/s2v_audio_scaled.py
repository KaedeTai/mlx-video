"""Try scaling audio_emb by 0.1x to see if smaller magnitude gives coherent output.
If it does, the issue is magnitude/scale. If it doesn't, the issue is elsewhere."""
import sys
sys.path.insert(0, "/Users/kaede/mlx-video")

import mlx.core as mx
import numpy as np
from pathlib import Path

from mlx_video.models.wan_2.config import WanModelConfig
from mlx_video.models.wan_2.generate import (
    load_t5_encoder, encode_text, load_vae_encoder, load_vae_decoder,
    preprocess_image, save_video, load_wan_model,
)
from mlx_video.models.wan_2.scheduler import FlowUniPCScheduler
from mlx_video.models.wan_2.audio_encoder import extract_wav2vec_features

MODEL_DIR = Path("/Users/kaede/mlx-video/mlx-models/Wan2.2-S2V-14B-MLX")
IMG = "/Users/kaede/movie/wang_wenchin/output/willy_portrait.png"
AUDIO = "/Users/kaede/movie/wang_wenchin/output/silence.wav"

AUDIO_SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
OUT = f"/Users/kaede/movie/wang_wenchin/output/willy_wan_s2v_ascale_{AUDIO_SCALE:.2f}.mp4"

config = WanModelConfig.wan22_s2v_14b()
mx.random.seed(42)

WIDTH, HEIGHT, NUM_FRAMES, STEPS = 512, 288, 25, 20
prompt = "A doctor at a desk speaking to camera, medium shot"

t5 = load_t5_encoder(MODEL_DIR / "t5_encoder.safetensors", config)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("google/umt5-xxl")
ctx = encode_text(t5, tok, prompt, config.text_len)
ctx_null = encode_text(t5, tok, config.sample_neg_prompt, config.text_len)
del t5
import gc; gc.collect(); mx.clear_cache()

img_t = preprocess_image(IMG, WIDTH, HEIGHT)
img_t = mx.transpose(img_t, (0, 4, 1, 2, 3))
vae_enc = load_vae_encoder(MODEL_DIR / "vae.safetensors", config)
z_ref = vae_enc.encode(img_t)[0]
del vae_enc; gc.collect(); mx.clear_cache()

t_latent = (NUM_FRAMES - 1) // 4 + 1
feats = extract_wav2vec_features(
    AUDIO, num_video_frames=t_latent, num_audio_token=config.num_audio_token,
    model_name="/Users/kaede/mlx-video/checkpoints/Wan2.2-S2V-14B/wav2vec2-large-xlsr-53-english"
)

model = load_wan_model(MODEL_DIR / "model.safetensors", config, None)

# Scale audio_emb inside inject
_orig_inject = model.audio_injector.inject
def scaled_inject(hidden_states, block_idx, audio_emb, audio_emb_global, F, N, seq_orig):
    scaled_emb = audio_emb * AUDIO_SCALE
    scaled_glob = audio_emb_global * AUDIO_SCALE if audio_emb_global is not None else None
    return _orig_inject(hidden_states, block_idx, scaled_emb, scaled_glob, F, N, seq_orig)
model.audio_injector.inject = scaled_inject

ctx_emb = model.embed_text([ctx, ctx_null])
ctx_cfg = mx.concatenate([ctx_emb[0:1], ctx_emb[1:2]], axis=0)
cross_kv = model.prepare_cross_kv(ctx_cfg)

f_grid = t_latent
h_grid = HEIGHT // 8 // 2
w_grid = WIDTH // 8 // 2
rope_cs = model.prepare_rope([(f_grid, h_grid, w_grid)] * 2)
target_shape = (16, f_grid, HEIGHT // 8, WIDTH // 8)
seq_len = f_grid * h_grid * w_grid

sched = FlowUniPCScheduler(num_train_timesteps=config.num_train_timesteps)
sched.set_timesteps(STEPS, shift=config.sample_shift)
latents = mx.random.normal(target_shape)
ts_list = sched.timesteps.tolist()

for i in range(STEPS):
    tv = ts_list[i]
    t_batch = mx.array([tv, tv])
    preds = model(
        [latents, latents], t=t_batch, context=ctx_cfg, seq_len=seq_len,
        audio_input=feats, ref_image_latent=z_ref, motion_history_latent=None,
        cross_kv_caches=cross_kv, rope_cos_sin=rope_cs,
    )
    np_cond, np_uncond = preds[0], preds[1]
    noise_pred = np_uncond + 4.5 * (np_cond - np_uncond)
    latents = sched.step(noise_pred[None], tv, latents[None]).squeeze(0)
    mx.eval(latents)
    if i % 5 == 0:
        print(f"step {i} tv={tv:.1f} std={float(latents.std()):.4f}")

del model, cross_kv; gc.collect(); mx.clear_cache()
vae = load_vae_decoder(MODEL_DIR / "vae.safetensors", config)
video = vae.decode(latents[None])
mx.eval(video)
video = np.array(video[0])
video = np.clip((video + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
video = video.transpose(1, 2, 3, 0)
save_video(video, OUT, fps=config.sample_fps)
print(f"saved {OUT}")
