"""Enhance: smoother motion (frame interpolation with RIFE, 2x or 3x the frame rate) and a light sharpen, with
ComfyUI's own FrameInterpolate and ImageSharpen nodes. On a render (added to its graph after the decode, so it's one
job), or on a finished video (Enhance… in its menu, as a new clip). The sound stays as it is.
"""
import folder_paths

from . import h3_graph

# Comfy-Org/frame_interpolation: RIFE 4.26 first (fast and made for this), any other RIFE or FILM file in the folder
# after it.
MODEL_FILES = ["rife_v4.26.safetensors", "rife_v4.26_heavy.safetensors", "rife_v4.25.safetensors", "film_net_fp16.safetensors"]
FRAMES = {1: "Off", 2: "2× · 48 fps", 3: "3× · 72 fps"}
# ImageSharpen: radius 1 (fine detail), sigma 1, alpha the amount.
SHARPEN = {"off": 0.0, "light": 0.3, "medium": 0.6, "strong": 1.0}
DEFAULT = {"frames": 2, "sharpen": "light"}

LOADER, INTERPOLATE, SHARPEN_NODE = "120", "121", "122"
VIDEO, PARTS = "123", "124"


def interpolation_model():
    try:
        files = folder_paths.get_filename_list("frame_interpolation")
    except Exception:
        return None
    for name in MODEL_FILES:
        if name in files:
            return name
    return next((f for f in files if f.lower().endswith((".safetensors", ".pt", ".pth", ".ckpt"))), None)


def status():
    return {"model": interpolation_model(), "frames": FRAMES, "sharpen": list(SHARPEN), "default": DEFAULT,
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


def clean(opts):
    """{frames, sharpen} as Enhance runs them; ValueError when there's nothing to do or no model for the frames."""
    opts = opts or {}
    try:
        frames = int(opts.get("frames", DEFAULT["frames"]))
    except (TypeError, ValueError):
        frames = DEFAULT["frames"]
    frames = frames if frames in FRAMES else DEFAULT["frames"]
    sharpen = opts.get("sharpen") if opts.get("sharpen") in SHARPEN else DEFAULT["sharpen"]
    if frames > 1 and not interpolation_model():
        raise ValueError(status()["why"])
    if frames == 1 and sharpen == "off":
        raise ValueError("Enhance has nothing to do: pick smoother motion, sharpening or both.")
    return {"frames": frames, "sharpen": sharpen}


def apply(graph, opts, images=None, fps=None):
    """Put Enhance between the frames and CreateVideo ("18"): interpolate, then sharpen; CreateVideo's frame rate
    goes up with the frames, so the length and the sound stay in step."""
    images = images or graph["18"]["inputs"]["images"]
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


def build(source, opts, name, audio, fps):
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
    apply(graph, opts, fps=fps)
    return graph
