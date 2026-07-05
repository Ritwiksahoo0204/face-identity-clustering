"""
Shared helper utilities used across the pipeline.
"""
import os
import json
import pickle
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(root_dir):
    """Recursively collect every image file under root_dir."""
    root = Path(root_dir)
    paths = [
        str(p) for p in root.rglob("*")
        if p.suffix.lower() in IMAGE_EXTS and p.is_file()
    ]
    return sorted(paths)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def save_pickle(obj, path):
    ensure_dir(str(Path(path).parent))
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj, path):
    ensure_dir(str(Path(path).parent))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)
