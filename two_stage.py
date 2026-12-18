"""Two-stage: lay the video out small, finish it big. One schedule split at a step: the render's own model runs the
first steps at the size picked (where H3 decides the motion, the camera and the layout, and does it best near its
own size), then the denoised picture is drawn up to 1080p or 1440p in H3's latent, noised again to where the
schedule is, and a model of your choice (the same one, or another H3 model) runs the remaining steps at the bigger
size, with the prompt and references given to it again. The sound carries on from the first stage as it is, still
noisy, and finishes with the picture.

After InitialOrange4024's description on r/MiniMaxH3AI (Singularity for the first steps at 480p, base ref2va for the
rest at 2K). Unlike the Refine pass, most steps run at the big size: real detail there, and slower.
"""
import copy
import json

from . import h3_graph, refine

SIZES = {0: "Off", 1080: "1080p", 1440: "1440p"}
OFFSET = 1000            # the finish's nodes: its own graph's ids plus this
SPLIT, SWITCH, LOADER, QUIET = "960", "961", "962", "963"
FINISH_SAMPLER = str(OFFSET + 15)   # its progress is steps switch+1 onwards (the app listens for this id)
DEFAULT = {"size": 0, "model": "", "switch": 3}


def clean(opts, steps, models):
    """{size, model, switch} as a render runs them, or None when it's off. models: the installed video models (id,
    name). ValueError when they can't run."""
    opts = opts or {}
    try:
        size = int(opts.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    if not size or size not in SIZES:
        return None
    model = next((m for m in models if opts.get("model") in (m["id"], m["name"])), None)
    if opts.get("model") and not model:
        raise ValueError("Two-stage: the finishing model %s isn't installed." % opts.get("model"))
    try:
        switch = int(opts.get("switch") or DEFAULT["switch"])
    except (TypeError, ValueError):
        switch = DEFAULT["switch"]
    if steps < 2:
        raise ValueError("Two-stage needs at least 2 steps: some for the start, the rest for the finish.")
    switch = max(1, min(steps - 1, switch))
    return {"size": size, "model": model["id"] if model else "", "switch": switch}


def _refs(value):
    """Every node id a node input refers to."""
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
        yield value[0]
    elif isinstance(value, dict):
        for v in value.values():
            yield from _refs(v)
    elif isinstance(value, list):
        for v in value:
            yield from _refs(v)


def _remap(value, ids):
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
        return [ids.get(value[0], value[0]), value[1]]
    if isinstance(value, dict):
        return {k: _remap(v, ids) for k, v in value.items()}
    if isinstance(value, list):
        return [_remap(v, ids) for v in value]
    return value


def _ancestors(graph, start):
    seen, todo = set(), [start]
    while todo:
        node = todo.pop()
        if node in seen or node not in graph:
            continue
        seen.add(node)
        todo.extend(_refs(graph[node]["inputs"]))
    return seen


def merge(graph, other):
    """Add another graph's nodes (already offset) to graph, sharing the nodes both have the same: the text encoder,
    the VAEs, and the model when the finish uses the same one, so nothing is loaded twice."""
    key = lambda node: json.dumps([node["class_type"], node["inputs"]], sort_keys=True)
    index = {key(node): nid for nid, node in graph.items()}
    ids, pending = {}, dict(other)
    while pending:
        progressed = False
        for nid in list(pending):
            refs = [r for r in _refs(pending[nid]["inputs"]) if r in pending]
            if refs:
                continue
            node = {"class_type": pending[nid]["class_type"], "inputs": _remap(pending[nid]["inputs"], ids)}
            node.update({k: v for k, v in pending[nid].items() if k not in ("class_type", "inputs")})
            node["inputs"] = _remap(pending[nid]["inputs"], ids)
            same = index.get(key(node))
            if same:
                ids[nid] = same
            else:
                graph[nid] = node
                index[key(node)] = nid
            del pending[nid]
            progressed = True
        if not progressed:   # a cycle can't happen in a ComfyUI graph; keep the rest as they are
            for nid, node in pending.items():
                graph[nid] = dict(node, inputs=_remap(node["inputs"], ids))
            break
    return ids


def apply(graph, clip, opts, images):
    """Turn a render's graph (h3_graph.build_graph's, at the start size) into a two-stage one. Returns what it runs
    ({size, model, switch, steps, width, height, upscaler}) or None when the render is already that big."""
    size = refine.target(int(clip["width"]), int(clip["height"]), opts["size"])
    if not size:
        return None
    width, height = size
    hyper_start = graph["12"]["class_type"] == "MMVisionHyperFlowSigmas"
    finish = dict(clip, profile=opts["model"] or clip["profile"], width=width, height=height)
    finish.pop("refine", None)
    total = int(graph["12"]["inputs"]["steps"])
    other = h3_graph.build_graph(finish, images, name="two_stage")
    hyper_finish = other["12"]["class_type"] == "MMVisionHyperFlowSigmas"
    if hyper_finish and not hyper_start:
        # HyperFlow runs on its own 4, 6 or 8-step grid: the whole schedule is its.
        total = min(8, max(4, 2 * round(total / 2)))
        graph["12"] = {"class_type": "MMVisionHyperFlowSigmas", "inputs": {"model": [str(OFFSET + 5), 0], "steps": total}}
    switch = max(1, min(total - 1, int(opts["switch"])))
    # Only what the finishing sampler needs, renumbered.
    other["15"]["inputs"]["sigmas"] = [SPLIT, 1]
    other["15"]["inputs"]["noise"] = [QUIET, 0]
    other["15"]["inputs"]["latent_image"] = [SWITCH, 0]
    keep = _ancestors(other, "15") - {SPLIT, QUIET, SWITCH}
    ids = {nid: str(OFFSET + int(nid)) for nid in keep}
    for fixed in (SPLIT, QUIET, SWITCH):
        ids[fixed] = fixed
    shifted = {ids[nid]: dict(other[nid], inputs=_remap(other[nid]["inputs"], ids)) for nid in keep}
    # The split and the switch first, so the finish's nodes can refer to them.
    graph[SPLIT] = {"class_type": "SplitSigmas", "inputs": {"sigmas": ["12", 0], "step": switch}}
    graph[QUIET] = {"class_type": "DisableNoise", "inputs": {}}
    graph["15"]["inputs"]["sigmas"] = [SPLIT, 0]
    up = refine.upscaler()
    graph[SWITCH] = {"class_type": "MMVisionStageSwitch", "inputs": {
        "noisy": ["15", 0], "denoised": ["15", 1], "sigmas": [SPLIT, 1], "width": width, "height": height,
        "seed": int(clip["seed"])}}
    if up:
        graph[LOADER] = {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": up}}
        graph[SWITCH]["inputs"]["upscale_model"] = [LOADER, 0]
    ids = merge(graph, shifted)
    sampler = ids.get(FINISH_SAMPLER, FINISH_SAMPLER)
    if graph["12"]["inputs"].get("model") == [str(OFFSET + 5), 0]:
        graph["12"]["inputs"]["model"] = [ids.get(str(OFFSET + 5), str(OFFSET + 5)), 0]
    # The video and its sound from the finish.
    graph["16"]["inputs"]["samples"] = [sampler, 0]
    graph["17"]["inputs"]["samples"] = [sampler, 0]
    return {"size": opts["size"], "model": finish["profile"], "switch": switch, "steps": total,
            "width": width, "height": height, "upscaler": up}
