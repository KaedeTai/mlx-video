#!/usr/bin/env python
"""Example 05 — Dr. Wang delivers a Mandarin greeting (real reference).

Uses a real face and real cleaned voice sample of Dr. Wang, showing that H3
handles Mandarin lip-sync as well as English.

    python example_05_drwang.py

Config: 512x768 / 49 frames / 30 steps  (medium preset, ~9 min).
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import run_example  # noqa: E402


PROMPT = "王博士溫暖地看著鏡頭說：大家好，我是王文欽博士。"


if __name__ == "__main__":
    run_example(
        prompt=PROMPT,
        ref_image=HERE / "assets" / "example_05_ref.jpg",
        ref_audio=HERE / "assets" / "example_05_audio.wav",
        output=HERE / "outputs" / "example_05_drwang.mp4",
        width=512, height=768, length=49, num_steps=30, seed=0,
    )
