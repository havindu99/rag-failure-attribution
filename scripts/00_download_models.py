"""Download the local GGUF generators into models/ (needed for scripts/04_generate.py and the demo app).
    python scripts/00_download_models.py            # 1.5B only (about 1 GB)
    python scripts/00_download_models.py --all      # 1.5B and 3B
Requires: pip install huggingface_hub"""
import argparse, pathlib, shutil
from huggingface_hub import hf_hub_download
ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = {"qwen1.5b": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
          "qwen3b": ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf")}
ap = argparse.ArgumentParser(); ap.add_argument("--all", action="store_true"); a = ap.parse_args()
(ROOT / "models").mkdir(exist_ok=True)
for name, (repo, fn) in MODELS.items():
    if name == "qwen3b" and not a.all: continue
    dst = ROOT / "models" / fn
    if dst.exists(): print("already there:", dst); continue
    p = hf_hub_download(repo, fn); shutil.copy(p, dst); print("saved", dst)
