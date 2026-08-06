#!/usr/bin/env python
"""Example 04 — Businessman delivers a quarterly announcement.

    python example_04_businessman.py

Config: 512x768 / 49 frames / 30 steps  (medium preset, ~9 min).
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import run_example  # noqa: E402


PROMPT = (
    "A businessman in a suit announces confidently to the boardroom: "
    "\"Our quarterly report shows strong growth.\""
)


if __name__ == "__main__":
    run_example(
        prompt=PROMPT,
        ref_image=HERE / "assets" / "example_04_ref.png",
        ref_audio=HERE / "assets" / "example_04_audio.wav",
        output=HERE / "outputs" / "example_04_businessman.mp4",
        width=512, height=768, length=49, num_steps=30, seed=99,
    )
