"""Refine faces: small, melted faces in a finished clip redrawn the way PixelAI Labs' H3 Face Fix does it
(https://github.com/Pixelailabs/ComfyUI-H3-FaceFix-PixelAILabs, MIT), on Carasibana's ComfyUI-H3-FaceRefine.

Each frame's face is tracked and cropped so it fills a 768 canvas. H3 redraws only the face inside the crop (a SAM 3.1
mask of it, when SAM is here) at 0.5 from the face picture you choose, with no prompt: the picture does the work. The
clip's real sound is locked in for the lips. Pasting back fades with the face's size: full fix for faces up to 110 px
tall (at 1080p), none from 180 px, so close-ups stay as H3 made them (redrawing them is what melted them before).
Without a face picture the clip's own prompt and pictures guide the redraw. The result is a new clip next to the
original, with the original sound.

Everything here is optional: without the packs, Vision offers no Refine faces.
"""

import os

from . import h3_graph

# The nodes the refine needs: the FaceRefine pack's, and the audio lock that drives the lips.
NODES = ("H3FaceTrackCrop", "H3InjectVideoLatent", "H3PerFrameDenoise", "H3FaceStitch", "MiniMaxH3NativeAudioLock")
DETECTOR = "face_yolov8m.pt"   # Bingsu/adetailer, in models/ultralytics/bbox
# The denoise of the redraw (H3 Face Fix: 0.5, euler / beta).
STRENGTHS = {"light": 0.4, "normal": 0.5, "strong": 0.6}
CANVAS = 768
CROP_FACTOR = 2.5
FADE = (110, 180, 1080)   # full fix up to, none from (face height in px), for a video this tall
SAM = "sam3.1_multiplex_fp16.safetensors"   # Comfy-Org/sam3.1, in models/checkpoints
SAM_NODES = ("SAM3_VideoTrack", "SAM3_TrackToMask")

# Graph nodes added to h3_graph's (whose loaders, LoRAs, RefMods, guider, sampler, decode and save it keeps).
VIDEO, PARTS, TRACK, INJECT, LOCK, PER_FRAME, STITCH, FACE = "60", "61", "62", "63", "64", "65", "66", "59"
FADE_NODE, SAM_LOAD, SAM_TEXT, SAM_TRACK, SAM_MASK, NOISE_MASK, DIFF, FACE_BIG, FACE_FIT = (
    "67", "68", "69", "70", "71", "72", "73", "74", "75")


def _classes():
    try:
        import nodes
        return nodes.NODE_CLASS_MAPPINGS
    except Exception:
        return {}


def detector():
    """The face detector as the tracker lists it (bbox/face_yolov8m.pt with Impact Pack), if its file is there."""
    track = _classes().get("H3FaceTrackCrop")
    if not track:
        return None
    try:
        choices = track.INPUT_TYPES()["required"]["detector"][0]
    except Exception:
        return None
    import folder_paths
    for name in choices:
        if os.path.basename(name.replace("\\", "/")) != DETECTOR:
            continue
        for key in ("ultralytics_bbox", "ultralytics"):
            try:
                if folder_paths.get_full_path(key, name):
                    return name
            except Exception:
                pass
        # The pack also looks in models/ultralytics/bbox when nothing registers that folder.
        if os.path.isfile(os.path.join(folder_paths.models_dir, "ultralytics", "bbox", os.path.basename(name))):
            return name
    return None


def sam():
    """The SAM 3.1 checkpoint that masks the face inside each crop, when it and ComfyUI's SAM 3 nodes are here."""
    if not all(n in _classes() for n in SAM_NODES):
        return None
    try:
        import folder_paths
        return next((f for f in folder_paths.get_filename_list("checkpoints")
                     if os.path.basename(f.replace("\\", "/")) == SAM), None)
    except Exception:
        return None


def why_not():
    """Why Refine faces can't run here, in words, or None."""
    have = _classes()
    if not all(n in have for n in NODES):
        return ("Refine faces needs the ComfyUI-H3-FaceRefine node pack and its audio lock. On RunPod: set "
                "ENABLE_FACEREFINE=true.")
    if not detector():
        return "Refine faces needs the face detector %s in models/ultralytics/bbox (gear menu › Models)." % DETECTOR
    return None


def models(video_models):
    """The video models a refine can use: not HyperFlow, whose fixed schedule can't re-render part of the way."""
    return [m for m in video_models if m.get("scheduler") != h3_graph.HYPERFLOW_SCHEDULE]


def has_audio(path):
    try:
        import av
        with av.open(path) as container:
            return bool(container.streams.audio)
    except Exception:
        return False


def build(clip, images, source, audio, face=None, strength="normal", name=None, files=None):
    """The graph that refines the faces of a finished clip.

    clip: the new clip (the source's prompt, pictures, LoRAs and RefMods, with the model and steps to refine with).
    source: the source video, as a path inside the output folder. audio: whether it has sound.
    face: an Add image picture of the face (a sharp close-up): H3 redraws the face from it alone, and it picks the
    face to follow when there are several. Without one, the largest face is redrawn from the clip's own prompt and
    pictures.
    """
    graph = h3_graph.build_graph(clip, images, files=files, name=name)
    if h3_graph.is_hyperflow(graph["1"]["inputs"].get("unet_name", "")):
        raise ValueError("HyperFlow can't refine faces: pick another model.")
    conditioning = graph["10"]["inputs"]
    refs = {k: v for k, v in conditioning.items() if k.startswith("ref_images.")}
    prompt = conditioning["prompt"]
    if face:
        # The face picture alone, at about 2 MP on H3's 32 px grid, and no prompt (H3 Face Fix).
        graph[FACE] = {"class_type": "MMVisionLoadStill", "inputs": {"file": face}}
        graph[FACE_BIG] = {"class_type": "ResizeImageMaskNode", "inputs": {
            "input": [FACE, 0], "resize_type": "scale total pixels", "resize_type.megapixels": 2.0, "scale_method": "area"}}
        graph[FACE_FIT] = {"class_type": "ResizeImageMaskNode", "inputs": {
            "input": [FACE_BIG, 0], "resize_type": "scale to multiple", "resize_type.multiple": 32, "scale_method": "area"}}
        refs, prompt = {"ref_images.ref_image_0": [FACE_FIT, 0]}, ""
    graph["10"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["2", 0], "vae": ["3", 0], "audio_vae": ["4", 0], "prompt": prompt,
        "width": [TRACK, 4], "height": [TRACK, 5], "length": [TRACK, 6], "ref_image_size": "match", **refs}}
    for gone in ("9", "17"):   # the live preview and the sound decode: the original sound is kept
        graph.pop(gone, None)

    graph[VIDEO] = {"class_type": "MMVisionLoadVideo", "inputs": {"file": source}}
    graph[PARTS] = {"class_type": "GetVideoComponents", "inputs": {"video": [VIDEO, 0]}}
    graph[TRACK] = {"class_type": "H3FaceTrackCrop", "inputs": {
        "images": [PARTS, 0], "detector": detector() or DETECTOR, "confidence": 0.35, "crop_factor": CROP_FACTOR,
        "canvas_width": CANVAS, "canvas_height": CANVAS, "canvas_mode": "manual",
        "smooth_window": 21, "size_smooth_window": 51, "smooth_method": "gaussian", "size_mode": "per_frame",
        "select": "largest_face", "identity_track": bool(face), "identity_threshold": 0.28,
        "identity_model": "insightface", "cut_detection": "none", "fallback_detector": "none"}}
    if face:
        graph[TRACK]["inputs"]["identity_reference"] = [FACE, 0]
    # How much of the fix each frame gets, from the face's size: close faces keep H3's own.
    graph[FADE_NODE] = {"class_type": "MMVisionFaceSizeFade", "inputs": {
        "transform": [TRACK, 1], "full_fix_below_px": FADE[0], "no_fix_above_px": FADE[1],
        "crop_factor": CROP_FACTOR, "reference_height": FADE[2]}}

    graph[INJECT] = {"class_type": "H3InjectVideoLatent", "inputs": {"av_latent": ["10", 1], "images": [TRACK, 0], "vae": ["3", 0]}}
    model, latent = ["5", 0], [INJECT, 0]
    if audio:
        graph[LOCK] = {"class_type": "MiniMaxH3NativeAudioLock", "inputs": {
            "model": model, "av_latent": latent, "audio_vae": ["4", 0], "audio": [PARTS, 1]}}
        model, latent = [LOCK, 0], [LOCK, 1]
    # Only the face inside the crop is redrawn (SAM 3.1's mask of it), and the sound is held as it is.
    masks = None
    if sam():
        graph[SAM_LOAD] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": sam()}}
        graph[SAM_TEXT] = {"class_type": "CLIPTextEncode", "inputs": {"text": "face", "clip": [SAM_LOAD, 1]}}
        graph[SAM_TRACK] = {"class_type": "SAM3_VideoTrack", "inputs": {
            "images": [TRACK, 0], "model": [SAM_LOAD, 0], "conditioning": [SAM_TEXT, 0],
            "detection_threshold": 0.5, "max_objects": 1, "detect_interval": 1}}
        graph[SAM_MASK] = {"class_type": "SAM3_TrackToMask", "inputs": {"track_data": [SAM_TRACK, 0], "object_indices": "0"}}
        masks = [SAM_MASK, 0]
    graph[NOISE_MASK] = {"class_type": "MMVisionFaceNoiseMask", "inputs": {"av_latent": latent, "grow": 12, "blur": 4}}
    if masks:
        graph[NOISE_MASK]["inputs"]["masks"] = masks
    graph[DIFF] = {"class_type": "DifferentialDiffusion", "inputs": {"model": model, "strength": 1.0}}
    graph["13"]["inputs"]["model"] = [DIFF, 0]
    graph["11"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    graph["12"] = {"class_type": "BasicScheduler", "inputs": {
        "model": [DIFF, 0], "scheduler": "beta", "steps": int(clip["steps"]), "denoise": STRENGTHS[strength]}}
    graph["15"]["inputs"]["latent_image"] = [NOISE_MASK, 0]
    graph[STITCH] = {"class_type": "H3FaceStitch", "inputs": {
        "base_images": [PARTS, 0], "refined_crops": ["16", 0], "transform": [FADE_NODE, 0], "paste_region": "face_only",
        "mask_dilation": 24, "feather": 24, "colour_match": 1.0, "blend": 1.0, "undetected_frames": "fade_out",
        "feather_scales_with_crop": False}}
    if masks:
        graph[STITCH]["inputs"]["masks"] = masks
    graph["18"] = {"class_type": "CreateVideo", "inputs": {"images": [STITCH, 0], "fps": [PARTS, 2]}}
    if audio:
        graph["18"]["inputs"]["audio"] = [PARTS, 1]
    return graph
