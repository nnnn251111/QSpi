"""Load the image detector from a local SAM3 image or video checkpoint."""
import json
from pathlib import Path


def detector_state(state):
    if any(key.startswith("detector_model.") for key in state):
        return {key.removeprefix("detector_model."): value for key, value in state.items()
                if key.startswith("detector_model.")}
    return state


def load_sam_image(path, device):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer, Sam3Config, Sam3ImageProcessorFast, Sam3Model, Sam3Processor

    path = Path(path)
    raw = json.loads((path / "config.json").read_text())
    video = raw.get("model_type") == "sam3_video"
    config = Sam3Config.from_dict(raw["detector_config"] if video else raw)
    config._attn_implementation = "sdpa"
    # CPU construction also initializes non-persistent positional buffers, absent from the checkpoint.
    model = Sam3Model(config)
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
        state = {key: weights.get_tensor(key) for key in weights.keys()
                 if not video or key.startswith("detector_model.")}
    state = detector_state(state)
    # A permissive load could silently leave random segmentation layers; require exact coverage.
    model.load_state_dict(state, strict=True, assign=True)
    count = sum(p.numel() for p in model.parameters())
    del state
    model = model.to(device).eval()
    processor_config = json.loads((path / "processor_config.json").read_text())
    image_config = dict(processor_config.get("image_processor", processor_config))
    image_config.pop("processor_class", None)
    processor = Sam3Processor(
        image_processor=Sam3ImageProcessorFast.from_dict(image_config),
        tokenizer=AutoTokenizer.from_pretrained(path, local_files_only=True),
        target_size=processor_config.get("target_size", 1008))
    report = {"source_model_type": raw.get("model_type"), "loaded_model_class": type(model).__name__,
              "selected_prefix": "detector_model." if video else "", "strict_state_dict": True,
              "missing_keys": [], "unexpected_keys": [], "parameters": count,
              "device": str(device), "weights": str(path / "model.safetensors")}
    return model, processor, report


def load_sam_video(path, device, adapter_path=None):
    """Use the complete local checkpoint, including tracker weights, without Hub access."""
    from transformers import Sam3VideoConfig, Sam3VideoModel, Sam3VideoProcessor

    path = Path(path)
    config = Sam3VideoConfig.from_pretrained(path, local_files_only=True)
    # Streaming must never buffer future frames to revise earlier training inputs.
    config.hotstart_delay = 0
    config.max_num_objects = 8
    config._attn_implementation = "sdpa"
    model, loading = Sam3VideoModel.from_pretrained(path, config=config,
        local_files_only=True, output_loading_info=True)
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete video checkpoint: {loading}")
    if adapter_path:
        import hashlib
        from safetensors.torch import load_file
        adapter_path=Path(adapter_path)
        metadata=json.loads((adapter_path/"adapter.json").read_text())
        config_sha=hashlib.sha256((path/"config.json").read_bytes()).hexdigest()
        if metadata.get("base_config_sha256")!=config_sha or metadata.get("prompt")!="apple":
            raise ValueError("SAM3 adapter does not match this base model or prompt")
        adapter=load_file(str(adapter_path/"context_delta.safetensors"),device=device)
        model._qspi_context_delta=adapter["context_delta"]
        model._qspi_adapter_down=adapter.get("adapter_down")
        model._qspi_adapter_up=adapter.get("adapter_up")
        model._qspi_context_prompt="apple"
    processor = Sam3VideoProcessor.from_pretrained(path, local_files_only=True)
    return model.to(device).eval(), processor, loading
