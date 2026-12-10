"""Enhance: a bigger picture (SeedVR2 upscaling to 1080p or 1440p), smoother motion (frame interpolation with RIFE,
2x or 3x the frame rate) and a light sharpen, all with ComfyUI's own nodes. On a render (added to its graph after the
decode, so it's one job), or on a finished video (Enhance… in its menu, as a new clip). The sound stays as it is.
Upscaling runs first, so the slow step only sees H3's own frames.
"""
import folder_paths

from . import h3_graph

# Comfy-Org/frame_interpolation: RIFE 4.26 first (fast and made for this), any other RIFE or FILM file in the folder
# after it.
MODEL_FILES = ["rife_v4.26.safetensors", "rife_v4.26_heavy.safetensors", "rife_v4.25.safetensors", "film_net_fp16.safetensors"]
FRAMES = {1: "Off", 2: "2× · 48 fps", 3: "3× · 72 fps"}
# ImageSharpen: radius 1 (fine detail), sigma 1, alpha the amount.
SHARPEN = {"off": 0.0, "light": 0.3, "medium": 0.6, "strong": 1.0}
# SeedVR2 (ComfyUI's native nodes, Comfy-Org/SeedVR2): the shorter side of the video after upscaling.
SIZES = {0: "Off", 1080: "1080p", 1440: "1440p"}
UPSCALE_FILES = ["seedvr2_3b_int8_convrot.safetensors", "seedvr2_7b_int8_convrot.safetensors",
                 "seedvr2_3b_old_int8_convrot.safetensors"]
UPSCALE_VAE = "seedvr2_ema_vae_fp16.safetensors"
UPSCALE_NODES = ("SeedVR2Preprocess", "SeedVR2Conditioning", "SeedVR2TemporalChunk", "SeedVR2TemporalMerge",
                 "SeedVR2PostProcessing", "ResizeImageMaskNode")
# How much of SeedVR2's own detail is kept: the rest is a plain (lanczos) enlargement of the same frames. SeedVR2 on
# its own draws hard, crisp outlines; mixed with the plain one they come out natural.
DETAIL = {"soft": 0.5, "medium": 0.7, "full": 1.0}
DEFAULT = {"frames": 2, "sharpen": "light", "size": 0, "detail": "medium"}

LOADER, INTERPOLATE, SHARPEN_NODE = "120", "121", "122"
VIDEO, PARTS = "123", "124"
UNET, UVAE, RESIZE, PREP, ENCODE, CHUNK, COND, SAMPLE, MERGE, DECODE, POST, BLEND = (str(n) for n in range(130, 142))


def interpolation_model():
    try:
        files = folder_paths.get_filename_list("frame_interpolation")
    except Exception:
        return None
    for name in MODEL_FILES:
        if name in files:
            return name
    return next((f for f in files if f.lower().endswith((".safetensors", ".pt", ".pth", ".ckpt"))), None)


def _files(kind):
    try:
        return folder_paths.get_filename_list(kind)
    except Exception:
        return []


def upscalers():
    """The SeedVR2 models in models/diffusion_models, the usual 3B first."""
    found = [f for f in _files("diffusion_models") if "seedvr2" in f.lower().replace("\\", "/").rsplit("/", 1)[-1]]
    known = [f for name in UPSCALE_FILES for f in found if f.replace("\\", "/").rsplit("/", 1)[-1] == name]
    return known + sorted(f for f in found if f not in known)


def upscale_vae():
    files = _files("vae")
    return next((f for f in files if f.replace("\\", "/").rsplit("/", 1)[-1] == UPSCALE_VAE), None) or \
        next((f for f in files if "seedvr2" in f.lower()), None)


def upscale_why():
    """None when upscaling can run here, else why not."""
    try:
        import nodes
        missing = [n for n in UPSCALE_NODES if n not in nodes.NODE_CLASS_MAPPINGS]
    except Exception:
        missing = []
    if missing:
        return ("Upscaling needs a newer ComfyUI (with its own SeedVR2 nodes): on RunPod set UPDATE_COMFYUI=true "
                "once, or update ComfyUI.")
    if not upscalers() or not upscale_vae():
        return ("Upscaling needs SeedVR2 (3B, about 3.7 GB with its VAE): on the Models page, or on RunPod "
                "ENABLE_UPSCALE=true.")
    return None


def status():
    return {"model": interpolation_model(), "frames": FRAMES, "sharpen": list(SHARPEN), "default": DEFAULT,
            "sizes": SIZES, "detail": list(DETAIL), "upscalers": upscalers(), "upscaleWhy": upscale_why(),
            "why": None if interpolation_model() else
            "Smoother motion needs a frame interpolation model (RIFE 4.26, 25 MB) in models/frame_interpolation: "
            "on the Models page, or on RunPod ENABLE_ENHANCE=true. Sharpening works without it."}


def frame_rate(path, fallback):
    """The video file's own frame rate (an imported one may not be 24)."""
    try:
        import av
        with av.open(path) as container:
            rate = container.streams.video[0].average_rate
            return float(rate) if rate else fallback
    except Exception:
        return fallback


def video_size(path):
    """(width, height) of the video file, or (0, 0)."""
    try:
        import av
        with av.open(path) as container:
            stream = container.streams.video[0]
            return int(stream.codec_context.width or 0), int(stream.codec_context.height or 0)
    except Exception:
        return 0, 0


def clean(opts):
    """{frames, sharpen, size, upscaler} as Enhance runs them; ValueError when there's nothing to do or no model
    for what was picked."""
    opts = opts or {}
    try:
        frames = int(opts.get("frames", DEFAULT["frames"]))
    except (TypeError, ValueError):
        frames = DEFAULT["frames"]
    frames = frames if frames in FRAMES else DEFAULT["frames"]
    sharpen = opts.get("sharpen") if opts.get("sharpen") in SHARPEN else DEFAULT["sharpen"]
    try:
        size = int(opts.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    size = size if size in SIZES else 0
    if frames > 1 and not interpolation_model():
        raise ValueError(status()["why"])
    out = {"frames": frames, "sharpen": sharpen, "size": size}
    if size:
        why = upscale_why()
        if why:
            raise ValueError(why)
        found = upscalers()
        out["upscaler"] = opts.get("upscaler") if opts.get("upscaler") in found else found[0]
        out["detail"] = opts.get("detail") if opts.get("detail") in DETAIL else DEFAULT["detail"]
    if frames == 1 and sharpen == "off" and not size:
        raise ValueError("Enhance has nothing to do: pick a bigger size, smoother motion, sharpening or a mix.")
    return out


def upscale(graph, opts, images, short=0):
    """SeedVR2, as ComfyUI's own template wires it: resize so the shorter side is the size, pad, encode, sample
    once (in chunks that fit the card's memory, crossfaded), decode, then crop back with the colours matched to
    the plain resize (LAB, the most faithful, so faces keep their colour). Nothing when the video is already as
    big."""
    size = opts.get("size") or 0
    if not size or (short and short >= size):
        return images
    graph[UNET] = {"class_type": "UNETLoader", "inputs": {"unet_name": opts.get("upscaler") or upscalers()[0],
                                                          "weight_dtype": "default"}}
    graph[UVAE] = {"class_type": "VAELoader", "inputs": {"vae_name": upscale_vae()}}
    graph[RESIZE] = {"class_type": "ResizeImageMaskNode", "inputs": {
        "input": images, "resize_type": "scale shorter dimension", "resize_type.shorter_size": size,
        "scale_method": "lanczos"}}
    graph[PREP] = {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": [RESIZE, 0]}}
    graph[ENCODE] = {"class_type": "VAEEncode", "inputs": {"pixels": [PREP, 0], "vae": [UVAE, 0]}}
    graph[CHUNK] = {"class_type": "SeedVR2TemporalChunk", "inputs": {
        "latent": [ENCODE, 0], "temporal_overlap": 2, "chunking_mode": "auto"}}
    graph[COND] = {"class_type": "SeedVR2Conditioning", "inputs": {"model": [UNET, 0], "vae_conditioning": [CHUNK, 0]}}
    graph[SAMPLE] = {"class_type": "KSampler", "inputs": {
        "model": [UNET, 0], "positive": [COND, 0], "negative": [COND, 1], "latent_image": [CHUNK, 0],
        "seed": 42, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    graph[MERGE] = {"class_type": "SeedVR2TemporalMerge", "inputs": {"latents": [SAMPLE, 0], "temporal_overlap": [CHUNK, 1]}}
    graph[DECODE] = {"class_type": "VAEDecode", "inputs": {"samples": [MERGE, 0], "vae": [UVAE, 0]}}
    graph[POST] = {"class_type": "SeedVR2PostProcessing", "inputs": {
        "images": [DECODE, 0], "original_resized_images": [RESIZE, 0], "color_correction_method": "lab"}}
    keep = DETAIL.get(opts.get("detail"), DETAIL[DEFAULT["detail"]])
    if keep >= 1.0:
        return [POST, 0]
    graph[BLEND] = {"class_type": "ImageBlend", "inputs": {
        "image1": [RESIZE, 0], "image2": [POST, 0], "blend_factor": keep, "blend_mode": "normal"}}
    return [BLEND, 0]


def apply(graph, opts, images=None, fps=None, short=0):
    """Put Enhance between the frames and CreateVideo ("18"): upscale, interpolate, then sharpen; CreateVideo's
    frame rate goes up with the frames, so the length and the sound stay in step. short: the video's shorter side
    before, when known (no upscaling when it's already that big)."""
    images = images or graph["18"]["inputs"]["images"]
    images = upscale(graph, opts, images, short)
    if opts["frames"] > 1:
        graph[LOADER] = {"class_type": "FrameInterpolationModelLoader", "inputs": {"model_name": interpolation_model()}}
        graph[INTERPOLATE] = {"class_type": "FrameInterpolate", "inputs": {
            "interp_model": [LOADER, 0], "images": images, "multiplier": opts["frames"]}}
        images = [INTERPOLATE, 0]
    if SHARPEN[opts["sharpen"]]:
        graph[SHARPEN_NODE] = {"class_type": "ImageSharpen", "inputs": {
            "image": images, "sharpen_radius": 1, "sigma": 1.0, "alpha": SHARPEN[opts["sharpen"]]}}
        images = [SHARPEN_NODE, 0]
    base = fps or graph["18"]["inputs"].get("fps")
    base = float(base) if isinstance(base, (int, float)) else float(h3_graph.FPS)
    graph["18"]["inputs"].update(images=images, fps=base * opts["frames"])
    return base * opts["frames"]


def build(source, opts, name, audio, fps, short=0):
    """A finished video (source: its path inside the output folder) enhanced into a new one."""
    graph = {
        VIDEO: {"class_type": "MMVisionLoadVideo", "inputs": {"file": source}},
        PARTS: {"class_type": "GetVideoComponents", "inputs": {"video": [VIDEO, 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": [PARTS, 0], "fps": float(fps)}},
        h3_graph.SAVE_NODE: {"class_type": "SaveVideo", "inputs": {
            "video": ["18", 0], "filename_prefix": "%s/clips/%s" % (h3_graph.ROOT, name), "format": "auto", "codec": "auto"}},
    }
    if audio:
        graph["18"]["inputs"]["audio"] = [PARTS, 1]
    apply(graph, opts, fps=fps, short=short)
    return graph
