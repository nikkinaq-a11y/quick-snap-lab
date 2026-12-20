"""Optional, locally executed Depth Anything V2 Small relative-depth estimation.

The first call downloads public model weights only. The image is not sent to
an inference service. The model produces relative inverse depth, not meters.
"""
from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

MODEL="depth-anything/Depth-Anything-V2-Small-hf"
_MODEL=None
_PROCESSOR=None

def available():
    return all(importlib.util.find_spec(p) is not None for p in ("torch","transformers"))

def normalize_prediction(prediction):
    data=np.asarray(prediction,dtype=np.float32)
    if data.ndim!=2 or not data.size or not np.isfinite(data).all():
        raise ValueError("Invalid depth-estimation output.")
    lo,hi=np.percentile(data,[1,99])
    if hi-lo<1e-8:
        return np.full(data.shape,.5,dtype=np.float32)
    return np.clip((data-lo)/(hi-lo),0,1).astype(np.float32)

def estimate_relative_depth(image, device="cpu"):
    if not available():
        raise RuntimeError("Optional depth dependencies are not installed. Run pip install -r requirements-depth.txt.")
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    global _MODEL,_PROCESSOR
    if device=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available on this Mac; use CPU.")
    if _MODEL is None:
        _PROCESSOR=AutoImageProcessor.from_pretrained(MODEL,trust_remote_code=False,use_fast=False)
        _MODEL=AutoModelForDepthEstimation.from_pretrained(MODEL,trust_remote_code=False,use_safetensors=True).eval()
    _MODEL.to(device)
    im=image.convert("RGB").copy()
    im.thumbnail((1250,1250),Image.Resampling.LANCZOS)
    inputs=_PROCESSOR(images=im,return_tensors="pt")
    inputs={key:value.to(device) for key,value in inputs.items()}
    with torch.inference_mode():
        pred=_MODEL(**inputs).predicted_depth
        pred=torch.nn.functional.interpolate(pred.unsqueeze(1),size=(im.height,im.width),mode="bicubic",align_corners=False)
    return normalize_prediction(pred.squeeze(0).squeeze(0).detach().float().cpu().numpy())

def main():
    parser=argparse.ArgumentParser(description="Create a 16-bit relative inverse-depth PNG (white=near).")
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=("cpu","mps"),default="cpu")
    args=parser.parse_args()
    if args.output.suffix.lower()!=".png":
        parser.error("Output must be a .png file.")
    if args.output.resolve()==args.input.resolve() or args.output.exists():
        parser.error("Choose a new output path; existing files are never overwritten.")
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass
    with Image.open(args.input) as source:
        image=ImageOps.exif_transpose(source).convert("RGB")
    rel=estimate_relative_depth(image,args.device)
    Image.fromarray(np.rint(rel*65535).astype(np.uint16)).save(args.output)
    print("Saved relative depth (white=near, not metric):",args.output)

if __name__=="__main__":
    main()
