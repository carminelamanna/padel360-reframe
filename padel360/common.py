"""Shared paths, configuration and platform helpers.

All heavy files (analysis outputs, audio, models, per-match config) live in a work directory,
outside the repository: $PADEL360_WORKDIR (default ~/padel360_work).
"""
import json
import os
import platform
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKDIR = Path(os.environ.get("PADEL360_WORKDIR", "~/padel360_work")).expanduser()
CLIPS = WORKDIR / "clips"      # per-clip analysis outputs (detections, ball, audio events, camera paths)
AUDIO = WORKDIR / "audio"      # full-match audio, sound scores, transcripts
MODELS = WORKDIR / "models"


def load_json(name, default=None):
    p = WORKDIR / name
    return json.load(open(p)) if p.exists() else ({} if default is None else default)


CAMERA = load_json("camera.json")    # lens calibration and director settings for this mount
MATCH = load_json("match.json")      # source folder, video files, minutes per file


def device():
    """Best available torch device: Apple GPU, NVIDIA GPU, or CPU."""
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


IS_MAC = platform.system() == "Darwin"
# hardware decode/encode on macOS; portable software codecs elsewhere
HWACCEL = ["-hwaccel", "videotoolbox"] if IS_MAC else []
VIDEO_ENCODER = ["-c:v", "hevc_videotoolbox", "-tag:v", "hvc1"] if IS_MAC else ["-c:v", "libx265", "-tag:v", "hvc1"]


def source_video(file_index):
    """Path of the n-th .insv file of the match (1-based)."""
    return f"{MATCH['source_dir']}/{MATCH['videos'][file_index - 1]}.insv"


def model_path(name):
    """Model file from the work directory, falling back to the repository's models/ folder."""
    p = MODELS / name
    return str(p if p.exists() else HERE.parent / "models" / name)
