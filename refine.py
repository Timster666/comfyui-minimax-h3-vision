"""Refine pass: a two-pass render. H3 renders at the size picked, the picture is drawn up to 1080p or 1440p in H3's
own latent (by a trained H3 latent upscaler when there is one), and H3 renders over it again, lightly, at the bigger
size: the same prompt, references, RefMods and LoRAs, conditioned again at that size. The sound of the first pass is
kept exactly. Past H3's native size the model is off its training, which is why this beats rendering big directly,
and why it adds detail H3 means rather than an upscaler's guess.

Recipe from roadmaus' ComfyUI-Continuity: with the trained upscaler a light refine (0.30, 3 steps) holds faces; drawn
up with bicubic it needs more.
"""
import copy

import folder_paths


SIZES = {0: "Off", 1080: "1080p", 1440: "1440p"}
UPSCALER_FILES = ["minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors", "minimax_h3_latent_upscaler_3d_fp16.safetensors",
                  "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors", "minimax_h3_latent_upscaler_3d_bf16.safetensors",
                  "h3_upscaler_lms_v0.1.safetensors"]   # LBH-123-AI renamed 3d_fp16 to 3d_conv_v1_fp16 (same file)
STEPS = 3
STRENGTH = {"trained": 0.30, "bicubic": 0.45}
STRENGTH_RANGE = (0.15, 0.7)
DEFAULT = {"size": 0, "strength": None}

COND, APPLY, SIGMAS, SPLIT, NOISE, GUIDER, LOADER, LATENT, SAMPLER = (str(n) for n in range(150, 159))
SAMPLER_NODE = SAMPLER   # its progress is the refine's steps (the app listens for this id)


def upscaler():
    """The trained H3 latent upscaler in models/latent_upscale_models, or None (bicubic)."""
    try:
        files = folder_paths.get_filename_list("latent_upscale_models")
    except Exception:
        return None
    base = lambda f: f.replace("\\", "/").rsplit("/", 1)[-1]
    for name in UPSCALER_FILES:
        found = next((f for f in files if base(f) == name), None)
        if found:
            return found
    return next((f for f in files if "h3" in base(f).lower() and "upscal" in base(f).lower()), None)


def status():
    up = upscaler()
    return {"sizes": SIZES, "upscaler": up, "steps": STEPS, "strength": STRENGTH["trained" if up else "bicubic"],
            "range": STRENGTH_RANGE,
            "why": None if up else "Without the trained H3 latent upscaler (691 MB) the picture is drawn up blurry and "
                                   "the refine has to work harder: on the Models page, or on RunPod ENABLE_REFINE=true."}


def clean(opts):
    """{size, strength} as the refine runs them, or None when it's off."""
    opts = opts or {}
    try:
        size = int(opts.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    if size not in SIZES or not size:
        return None
    try:
        strength = float(opts.get("strength"))
    except (TypeError, ValueError):
        strength = status()["strength"]
    strength = round(min(STRENGTH_RANGE[1], max(STRENGTH_RANGE[0], strength)), 2)
    return {"size": size, "strength": strength}


def target(width, height, size):
    """The bigger canvas: the shorter side at size, on H3's 32 px grid. None when it isn't bigger."""
    short = min(width, height)
    if size <= short:
        return None
    k = size / short
    return int(round(width * k / 32)) * 32, int(round(height * k / 32)) * 32


def apply(graph, clip, opts):
    """Add the refine pass to a render's graph (h3_graph.build_graph's): between the sampler ("15") and the decode
    ("16"). Returns what it ran ({size, strength, steps, width, height, upscaler}) or None when the render is
    already that big."""
    size = target(int(clip["width"]), int(clip["height"]), opts["size"])
    if not size:
        return None
    width, height = size
    # The conditioning again at the bigger size: references and keyframes encoded to match the bigger latent.
    graph[COND] = copy.deepcopy(graph["10"])
    graph[COND]["inputs"].update(width=width, height=height)
    conditioning = [COND, 0]
    # Middle keyframes again, on the bigger latent (Add Guide fits each picture to it).
    from .h3_graph import KEYFRAME_NODE
    n = 0
    while str(KEYFRAME_NODE + n) in graph:
        guide = str(KEYFRAME_NODE + 40 + n)
        graph[guide] = copy.deepcopy(graph[str(KEYFRAME_NODE + n)])
        graph[guide]["inputs"].update(positive=conditioning, latent=[COND, 1])
        conditioning = [guide, 0]
        n += 1
    from . import refmod_bridge
    if refmod_bridge.APPLY_NODE in graph:
        graph[APPLY] = copy.deepcopy(graph[refmod_bridge.APPLY_NODE])
        graph[APPLY]["inputs"]["conditioning"] = conditioning
        conditioning = [APPLY, 0]
    # The end of a longer schedule, as a partial denoise: strength of it, about STEPS steps.
    if graph["12"]["class_type"] == "MMVisionHyperFlowSigmas":
        graph[SIGMAS] = dict(graph["12"], inputs=dict(graph["12"]["inputs"], steps=8))
        total = 8
    else:
        total = max(STEPS, int(round(STEPS / opts["strength"])))
        graph[SIGMAS] = copy.deepcopy(graph["12"])
        graph[SIGMAS]["inputs"]["steps"] = total
    steps = max(1, int(round(total * opts["strength"])))
    graph[SPLIT] = {"class_type": "SplitSigmasDenoise", "inputs": {"sigmas": [SIGMAS, 0], "denoise": opts["strength"]}}
    graph[NOISE] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(clip["seed"])}}
    graph[GUIDER] = {"class_type": "BasicGuider", "inputs": {"model": graph["13"]["inputs"]["model"], "conditioning": conditioning}}
    graph[LATENT] = {"class_type": "MMVisionRefineLatent", "inputs": {"samples": ["15", 0], "width": width, "height": height}}
    up = upscaler()
    if up:
        graph[LOADER] = {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": up}}
        graph[LATENT]["inputs"]["upscale_model"] = [LOADER, 0]
    graph[SAMPLER] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": [NOISE, 0], "guider": [GUIDER, 0], "sampler": ["11", 0], "sigmas": [SPLIT, 1], "latent_image": [LATENT, 0]}}
    # The picture from the refine; the sound stays the first pass's.
    graph["16"]["inputs"]["samples"] = [SAMPLER, 0]
    return {"size": opts["size"], "strength": opts["strength"], "steps": steps, "width": width, "height": height,
            "upscaler": up}
