"""CPU-only installation audit; it never loads model weights onto a GPU."""
import importlib.metadata
import json
from pathlib import Path

from transformers import Qwen2_5_VLForConditionalGeneration, Sam3Model, Sam3Processor
from qspi.run import ROOT, model_ready

result = {
    "versions": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "transformers", "huggingface-hub")},
    "qwen_class": Qwen2_5_VLForConditionalGeneration.__name__,
    "sam3_class": Sam3Model.__name__,
    "sam3_processor": Sam3Processor.__name__,
    "qwen_weights_complete": model_ready(ROOT / "models/Qwen2.5-VL-3B-Instruct"),
    "sam3_weights_complete": model_ready(ROOT / "models/SAM3"),
    "scope": "CPU import and local file checks only; no generation/segmentation/robot execution",
}
print(json.dumps(result, indent=2))
