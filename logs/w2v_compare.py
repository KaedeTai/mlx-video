"""Compare wav2vec2 output magnitudes: default HF vs bundled Wan model."""
import numpy as np
import torch
import librosa
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

WAV = "/Users/kaede/movie/wang_wenchin/output/silence.wav"
wav, sr = librosa.load(WAV, sr=16000, mono=True)

BUNDLED = "/Users/kaede/mlx-video/checkpoints/Wan2.2-S2V-14B/wav2vec2-large-xlsr-53-english"

for name in ["facebook/wav2vec2-large-xlsr-53", BUNDLED, "jonatasgrosman/wav2vec2-large-xlsr-53-english"]:
    print(f"\n===== {name} =====")
    try:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(name)
        model = Wav2Vec2Model.from_pretrained(name).eval()
        with torch.no_grad():
            inputs = fe(wav, sampling_rate=16000, return_tensors="pt")
            out = model(**inputs, output_hidden_states=True, return_dict=True)
            hs = torch.stack(out.hidden_states, dim=1)  # (1, N, T, D)
            print(f"  num hidden_states: {len(out.hidden_states)}")
            print(f"  stacked shape: {hs.shape}")
            print(f"  overall: min={hs.min():.2f} max={hs.max():.2f} mean={hs.mean():.2f} std={hs.std():.2f}")
            for li in [0, 5, 12, 20, 24]:
                if li < hs.shape[1]:
                    layer = hs[0, li]
                    print(f"  layer {li}: min={layer.min():.2f} max={layer.max():.2f} std={layer.std():.2f}")
    except Exception as e:
        print(f"  ERROR: {e}")
