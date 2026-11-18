#!/usr/bin/env python3
"""Edit a photo with a text instruction through a running ComfyUI server (start it with ./scripts/start_comfy.sh).

Three models, each with its own ComfyUI graph:
  krea2   Krea 2 Turbo edit, 8 steps, one image                      (main model)
  q21     Qwen-Image 2.1, 6-step speed LoRA (or 25 steps with --quality), up to 10 images
  flux3   FLUX 3 Image Klein, 16 steps, up to 10 images

Examples:
  python edit.py krea2 photo.jpg "Change the sky to a sunset, keep everything else identical"
  python edit.py q21   photo.jpg "The man in image 1 now wears the jacket from image 2" --ref jacket.jpg
  python edit.py flux3 photo.jpg "Photo of the woman from <ref_image_0> wearing the dress from <ref_image_1>" --ref dress.jpg
  python edit.py krea2 photo.jpg --batch prompts.txt --prefix "Same person as in the photo."

Prompt conventions: q21 calls the images "image 1", "image 2", ...; flux3 calls them <ref_image_0>,
<ref_image_1>, ... and works best with a full description of the final photo rather than an order.
Results are written to ./outputs.
"""
import argparse
import json
import random
import sys
import time
import urllib.request
import uuid
from pathlib import Path

HOST = "http://127.0.0.1:8188"
OUT = Path(__file__).resolve().parent / "outputs"

# Model files, as placed in ComfyUI/models by scripts/download_models.sh
KREA2 = dict(unet="Krea2_turbo_uncensored_edit_v1.1-Q4_K_M.gguf", clip="qwen3vl_4b_int8_convrot.safetensors",
             vae="qwen_image_vae.safetensors")
Q21 = dict(unet="qwen-image-2.1-uncensored-omni-Q5_K_M.gguf", clip="qwen3vl_8b_w4a8.safetensors",
           vae="qwen_image_2.1_vae_bf16.safetensors", lora="p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors")
FLUX3 = dict(unet="FLUX-3-Image-Klein-AD-Q5_K.gguf", clip="qwen3vl_4b_int8_convrot.safetensors",
             vae="flux3-klein-ae.safetensors")
MAX_IMAGES = {"krea2": 1, "q21": 10, "flux3": 10}


# --- ComfyUI HTTP API -------------------------------------------------------------------------------

def api(path: str, data: bytes | None = None, ctype: str = "application/json") -> bytes:
    req = urllib.request.Request(HOST + path, data=data, headers={"Content-Type": ctype} if data else {})
    with urllib.request.urlopen(req) as r:
        return r.read()


def upload(path: Path) -> str:
    """Upload an image to ComfyUI's input folder; return the name ComfyUI stored it under."""
    b = "----x" + uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + path.read_bytes() + \
           f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{b}--\r\n".encode()
    return json.loads(api("/upload/image", body, f"multipart/form-data; boundary={b}"))["name"]


def run(graph: dict) -> bytes:
    """Queue a graph, wait for it, return the PNG bytes of the saved image."""
    pid = json.loads(api("/prompt", json.dumps({"prompt": graph, "client_id": "edit.py"}).encode()))["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(2)
        h = json.loads(api(f"/history/{pid}")).get(pid)
        if h and (h["status"].get("completed") or h["status"].get("status_str") == "error"):
            break
        print(f"\r  {time.time() - t0:5.0f}s", end="", flush=True)
    print(f"\r  {time.time() - t0:5.0f}s")
    if h["status"].get("status_str") == "error":
        for m in h["status"].get("messages", []):
            if m[0] == "execution_error":
                raise RuntimeError(f"{m[1].get('node_type')}: {m[1].get('exception_message')}")
        raise RuntimeError(json.dumps(h["status"])[:1000])
    img = h["outputs"]["save"]["images"][0]
    return api(f"/view?filename={img['filename']}&subfolder={img['subfolder']}&type={img['type']}")


# --- graphs -----------------------------------------------------------------------------------------

def scale_nodes(n_imgs: int, a) -> dict:
    """Main image -> ~res x res; references -> ~ref_res x ref_res (fewer tokens, much faster)."""
    return {f"scaled{i}": {"class_type": "ImageScaleToTotalPixels", "inputs": {
                "image": [f"img{i}", 0], "upscale_method": "lanczos", "resolution_steps": 32,
                "megapixels": (a.res if i == 0 else a.ref_res) ** 2 / 1e6}}
            for i in range(n_imgs)}


def graph_krea2(n_imgs: int, prompt: str, a) -> dict:
    # the model author's workflow: TextEncodeQwenImageEdit + krea2 text encoder, turbo 8 steps at cfg 1
    return {
        "unet": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": a.unet or KREA2["unet"]}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": KREA2["clip"], "type": "krea2", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": KREA2["vae"]}},
        "pos": {"class_type": "TextEncodeQwenImageEdit", "inputs": {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt, "image": ["scaled0", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": "low quality"}},
        "lat": {"class_type": "VAEEncode", "inputs": {"pixels": ["scaled0", 0], "vae": ["vae", 0]}},
        "ks": {"class_type": "KSampler", "inputs": {
            "model": ["unet", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["lat", 0],
            "seed": a.seed, "steps": a.steps or 8, "cfg": a.cfg or 1.0,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": "krea2"}},
    }


def graph_q21(n_imgs: int, prompt: str, a) -> dict:
    fast = not a.quality
    g = {
        "unet": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": a.unet or Q21["unet"]}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": Q21["clip"], "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": Q21["vae"]}},
        "enc": {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt, "negative_prompt": a.negative,
            # 0 = keep each image's own size: main image and references are pre-scaled separately
            "resolution": 0, **{f"images.image_{i + 1}": [f"scaled{i}", 0] for i in range(n_imgs)}}},
        "cache": {"class_type": "QwenImage21Cache", "inputs": {"model": ["lora" if fast else "unet", 0], "device": "auto", "dtype": "default"}},
        "ks": {"class_type": "KSampler", "inputs": {
            "model": ["cache", 0], "positive": ["enc", 0], "negative": ["enc", 1], "latent_image": ["enc", 2],
            "seed": a.seed, "steps": a.steps or (6 if fast else 25), "cfg": a.cfg or 1.0,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": "q21"}},
    }
    if fast:
        g["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["unet", 0], "lora_name": Q21["lora"], "strength_model": 1.0}}
    return g


def graph_flux3(n_imgs: int, prompt: str, a) -> dict:
    # distilled Klein: 16 steps, cfg 1, negative = zeroed positive (as in ComfyUI's official template)
    return {
        "unet": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": a.unet or FLUX3["unet"]}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": FLUX3["clip"], "type": "flux3", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": FLUX3["vae"]}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}},
        "neg": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}},
        "ref": {"class_type": "ReferenceMultiLatent", "inputs": {
            "positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0],
            "resolution": "keep resolution",  # pre-scaled; the output takes the main image's size
            **{f"images.image{i}": [f"scaled{i}", 0] for i in range(n_imgs)}}},
        "ks": {"class_type": "KSampler", "inputs": {
            "model": ["unet", 0], "positive": ["ref", 0], "negative": ["ref", 1], "latent_image": ["ref", 2],
            "seed": a.seed, "steps": a.steps or 16, "cfg": a.cfg or 1.0,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": "flux3"}},
    }


GRAPHS = {"krea2": graph_krea2, "q21": graph_q21, "flux3": graph_flux3}


def build(a, names: list[str], prompt: str, seed: int) -> dict:
    a2 = argparse.Namespace(**{**vars(a), "seed": seed})
    g = GRAPHS[a.model](len(names), prompt, a2)
    g.update(scale_nodes(len(names), a2))
    for i, n in enumerate(names):
        g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": n}}
    return g


# --- entry points -----------------------------------------------------------------------------------

def edit_once(a, names: list[str]) -> None:
    try:
        data = run(build(a, names, a.prompt, a.seed))
    except RuntimeError as e:
        sys.exit(f"error: {e}")
    OUT.mkdir(exist_ok=True)
    dst = OUT / f"{a.image.stem}_{a.model}_{a.seed}.png"
    dst.write_bytes(data)
    print(f"-> {dst}")


def edit_batch(a, names: list[str]) -> None:
    """One output per line of the prompt file, all from the same source image (consistent subject)."""
    lines = a.batch.read_text().splitlines()
    prompts = [l.strip() for l in lines if l.strip() and not l.lstrip().startswith("#")]
    outdir = OUT / f"batch_{a.image.stem}_{a.model}_{time.strftime('%Y%m%d-%H%M')}"
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"{len(prompts)} prompts -> {outdir}")
    t0 = time.time()
    for k, prompt in enumerate(prompts, 1):
        full = f"{a.prefix} {prompt}".strip()
        seed = a.seed + k - 1  # different but reproducible seed per image
        print(f"\n[{k}/{len(prompts)}] seed {seed}: {full[:90]}")
        try:
            data = run(build(a, names, full, seed))
        except RuntimeError as e:
            print(f"  error, skipping: {e}")
            continue
        dst = outdir / f"{k:02d}_seed{seed}.png"
        dst.write_bytes(data)
        with open(outdir / "prompts.tsv", "a") as log:
            log.write(f"{dst.name}\t{full}\n")
        print(f"  -> {dst}")
    print(f"\nbatch done in {(time.time() - t0) / 60:.0f} min -> {outdir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=list(GRAPHS))
    p.add_argument("image", type=Path)
    p.add_argument("prompt", nargs="?", help="edit instruction (omit with --batch)")
    p.add_argument("--batch", type=Path, help="text file with one prompt per line: one output per line")
    p.add_argument("--prefix", default="", help="text prepended to every --batch prompt")
    p.add_argument("--ref", type=Path, action="append", default=[], help="extra reference image (repeatable)")
    p.add_argument("--quality", action="store_true", help="q21: no speed LoRA, 25 steps (about 4x slower)")
    p.add_argument("--steps", type=int)
    p.add_argument("--cfg", type=float)
    p.add_argument("--res", type=int, default=1024, help="output ~res x res pixels, aspect kept (default 1024)")
    p.add_argument("--ref-res", type=int, default=640, help="references ~ref_res x ref_res (default 640)")
    p.add_argument("--seed", type=int, default=random.randint(0, 2**48))
    p.add_argument("--negative", default=" ", help="q21 only, used when --cfg > 1")
    p.add_argument("--unet", help="use a different diffusion model file (e.g. another GGUF quant)")
    a = p.parse_args()

    files = [a.image, *a.ref]
    if len(files) > MAX_IMAGES[a.model]:
        sys.exit(f"{a.model} accepts at most {MAX_IMAGES[a.model]} images in total")
    for f in files:
        if not f.is_file():
            sys.exit(f"not found: {f}")
    if not a.batch and not a.prompt:
        sys.exit("give a prompt, or --batch FILE")
    try:
        api("/system_stats")
    except OSError:
        sys.exit("ComfyUI is not running: start it with ./scripts/start_comfy.sh")

    names = [upload(f) for f in files]
    if a.batch:
        edit_batch(a, names)
    else:
        edit_once(a, names)


if __name__ == "__main__":
    main()
