"""Put the three FLUX.3 Klein files where ComfyUI looks for them, when the worker starts.

For each file, the first source that has it wins:
  1. Runpod's cached model (the endpoint's "Model" setting). No HF_TOKEN needed here.
  2. A copy saved earlier on an attached global or network volume.
  3. A download from Hugging Face, using the HF_TOKEN endpoint secret, then saved to the
     volume if there is one.
Global volumes have no file locking or atomic rename, so downloads run on the worker's own
disk and are copied over, with a small ".complete" marker written last.
On failure ComfyUI still starts, so the job returns an error instead of crash-looping.
"""
import glob
import os
import shutil
import sys

REPO = "black-forest-labs/flux-3-image-klein-comfy"
FILES = [
    "diffusion_models/flux3-image-klein-bf16.safetensors",
    "text_encoders/qwen3vl_4b_bf16.safetensors",
    "vae/flux2-vae.safetensors",
]
MODELS = "/comfyui/models"
VOLUME = "/runpod-volume"
CACHE = "/runpod-volume/huggingface-cache/hub"
LOCAL = "/opt/flux3-models"


def log(msg):
    print(f"fetch_flux3: {msg}", flush=True)


def cached(file):
    """Look in every cached repo, so a smaller repo of your own works too."""
    pattern = os.path.join(CACHE, "models--*", "snapshots", "*", "**", os.path.basename(file))
    return next((p for p in sorted(glob.glob(pattern, recursive=True)) if os.path.isfile(p)), None)


def complete(path):
    try:
        with open(path + ".complete") as f:
            return int(f.read()) == os.path.getsize(path)
    except (OSError, ValueError):
        return False


def download(file):
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("not in Runpod's model cache or on a volume, and HF_TOKEN is not set")
    from huggingface_hub import hf_hub_download

    log(f"downloading {file}")
    try:
        return hf_hub_download(REPO, file, token=token, local_dir=LOCAL)
    except Exception as e:
        raise RuntimeError(f"download failed ({type(e).__name__}). Check HF_TOKEN and that its account "
                           f"accepted the licence at https://huggingface.co/{REPO}\n{e}") from e


def save_to_volume(src, dst):
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        with open(dst + ".complete", "w") as f:
            f.write(str(os.path.getsize(src)))
        log("saved to the volume" if complete(dst) else "volume copy could not be confirmed yet")
    except OSError as e:
        log(f"could not save to the volume, using this worker's copy ({e})")


def locate(file):
    path = cached(file)
    if path:
        return path, "Runpod model cache"
    stored = os.path.join(VOLUME, "models", file)
    if complete(stored):
        return stored, "volume"
    path = download(file)
    # The model cache shares the volume's path, so only save there when it isn't in use.
    if os.path.isdir(VOLUME) and not os.path.isdir(CACHE):
        save_to_volume(path, stored)
    return path, "download"


def main():
    failed = False
    for file in FILES:
        try:
            path, source = locate(file)
        except RuntimeError as e:
            log(f"MISSING {file}: {e}")
            failed = True
            continue
        link = os.path.join(MODELS, file)
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(path, link)
        log(f"ready: {file} (from {source})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
