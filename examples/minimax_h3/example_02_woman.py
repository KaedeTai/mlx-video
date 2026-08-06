#!/usr/bin/env python
"""Example 02 — Young woman gives a warm greeting.

    python example_02_woman.py

Config: 384x576 / 33 frames / 30 steps  (fast preset, ~5 min).
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import run_example  # noqa: E402


PROMPT = (
    "A young woman smiles warmly and says: "
    "\"Thank you for being here today.\""
)


if __name__ == "__main__":
    run_example(
        prompt=PROMPT,
        ref_image=HERE / "assets" / "example_02_ref.png",
        ref_audio=HERE / "assets" / "example_02_audio.wav",
        output=HERE / "outputs" / "example_02_woman.mp4",
        width=384, height=576, length=33, num_steps=30, seed=123,
    )
