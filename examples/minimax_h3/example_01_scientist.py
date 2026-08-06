#!/usr/bin/env python
"""Example 01 — Middle-aged scientist explains a biology fact.

    python example_01_scientist.py

Config: 384x576 / 33 frames / 30 steps  (fast preset, ~5 min on M-series).
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import run_example  # noqa: E402


PROMPT = (
    "A middle-aged scientist speaks calmly to the camera and says: "
    "\"The mitochondria is the powerhouse of the cell.\""
)


if __name__ == "__main__":
    run_example(
        prompt=PROMPT,
        ref_image=HERE / "assets" / "example_01_ref.png",
        ref_audio=HERE / "assets" / "example_01_audio.wav",
        output=HERE / "outputs" / "example_01_scientist.mp4",
        width=384, height=576, length=33, num_steps=30, seed=42,
    )
