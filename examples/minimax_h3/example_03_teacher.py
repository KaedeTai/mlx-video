#!/usr/bin/env python
"""Example 03 — Elder teacher explains a physics concept.

    python example_03_teacher.py

Config: 512x768 / 49 frames / 30 steps  (medium preset, ~9 min).
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import run_example  # noqa: E402


PROMPT = (
    "An older teacher explains gently to a student: "
    "\"Water molecules always seek balance.\""
)


if __name__ == "__main__":
    run_example(
        prompt=PROMPT,
        ref_image=HERE / "assets" / "example_03_ref.png",
        ref_audio=HERE / "assets" / "example_03_audio.wav",
        output=HERE / "outputs" / "example_03_teacher.mp4",
        width=512, height=768, length=49, num_steps=30, seed=7,
    )
