"""Speed: render settings that live as nodes rather than ComfyUI launch flags, put into every graph Vision queues.

- Attention: which attention ComfyUI runs the models with (Sage, Flash, xformers, Comfy Kitchen INT8, PyTorch), from
  the ones installed here. "auto" leaves ComfyUI's own choice (its launch flags), and adds nothing.
- Torch compile: ComfyUI's own TorchCompileModel (inductor). The first render at a new size compiles, slower; the next
  ones are faster.

Kept for this ComfyUI, not per project (models/mmvision_speed.json), and added when a job goes to ComfyUI's queue, so
held jobs going back in after a restart get what's set then.
"""
import copy
import importlib.util
import json
import os

from . import model_store

BACKENDS = {  # ComfyUI's registered attention name: label
    "sage": "Sage Attention",
    "sage3": "Sage Attention 3 (Blackwell)",
    "flash": "Flash Attention",
    "xformers": "xformers",
    "comfy_kitchen_int8": "Comfy Kitchen INT8",
    "pytorch": "PyTorch",
}
DEFAULT = {"attention": "auto", "compile": False}
# The nodes that run a model: the model they're given gets the patches (once per model).
RUNS_MODEL = {"BasicGuider", "CFGGuider", "DualCFGGuider", "KSampler", "KSamplerAdvanced", "SamplerCustom"}
FIRST_ID = 900


def settings_file():
    return os.path.join(model_store.models_dir(), "mmvision_speed.json")


def read():
    try:
        with open(settings_file(), encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    return {**DEFAULT, **{k: data[k] for k in DEFAULT if k in data}}


def write(opts):
    clean = {"attention": opts.get("attention") if opts.get("attention") in ("auto", *backends()) else "auto",
             "compile": bool(opts.get("compile")) and compile_why() is None}
    path = settings_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(clean, f)
    os.replace(path + ".tmp", path)
    return clean


def backends():
    """The attention choices this ComfyUI has (installed, and switchable per model)."""
    try:
        import comfy.model_patcher
        from comfy.ldm.modules import attention
        if not hasattr(comfy.model_patcher.ModelPatcher, "set_model_optimized_attention"):
            return []
        return [name for name in BACKENDS if name in attention.REGISTERED_ATTENTION_FUNCTIONS]
    except Exception:
        return []


def compile_why():
    """None when torch compile can run here, else why not."""
    try:
        import nodes
        if "TorchCompileModel" not in nodes.NODE_CLASS_MAPPINGS:
            return "This ComfyUI has no TorchCompileModel node."
    except Exception:
        pass
    if importlib.util.find_spec("triton") is None:
        return "Torch compile needs Triton (pip install triton, or triton-windows on Windows)."
    return None


def status():
    names = backends()
    return {**read(), "backends": {name: BACKENDS[name] for name in names}, "compileWhy": compile_why(),
            "attentionWhy": None if names else "This ComfyUI can't switch attention per model: update ComfyUI."}


def apply(graph, opts=None):
    """A copy of the graph with the speed settings in front of each model that renders. The graph itself is left as
    it was (it's what's kept for a held job)."""
    opts = opts or read()
    attention = opts.get("attention") if opts.get("attention") in backends() else None
    compile_on = bool(opts.get("compile")) and compile_why() is None
    if not attention and not compile_on:
        return graph
    graph = copy.deepcopy(graph)
    patched = {}

    def add(node):
        n = FIRST_ID
        while str(n) in graph:
            n += 1
        graph[str(n)] = node
        return [str(n), 0]
    for node in list(graph.values()):
        source = node.get("inputs", {}).get("model")
        if node.get("class_type") not in RUNS_MODEL or not isinstance(source, list):
            continue
        key = (str(source[0]), source[1])
        if key not in patched:
            model = source
            if attention:
                model = add({"class_type": "MMVisionAttention", "inputs": {"model": model, "backend": attention}})
            if compile_on:
                model = add({"class_type": "TorchCompileModel", "inputs": {"model": model, "backend": "inductor"}})
            patched[key] = model
        node["inputs"]["model"] = patched[key]
    return graph
