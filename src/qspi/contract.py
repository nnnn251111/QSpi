import json
from pathlib import Path

import numpy as np

TASK = "pick the red apple and place it on the black plate"
CAMERAS = ("head_left", "wrist_left", "wrist_right")
ORDER = "right J1..J7, right gripper, left J1..J7, left gripper"


def validate_plan(plan):
    if not isinstance(plan, dict) or plan.get("supported") is not True:
        raise ValueError("Instruction/scene is unsupported or target is missing")
    if plan.get("object") != "red apple" or plan.get("destination") != "black plate":
        raise ValueError("Only red apple to black plate is supported")
    for key in ("object_box", "destination_box"):
        box = np.asarray(plan.get(key), dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError(f"Invalid {key}")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
            raise ValueError(f"{key} must be xyxy in normalized 0..1000 coordinates")
    return plan


def parse_json(text):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as original:
        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char == "{":
                try:
                    value, _ = decoder.raw_decode(text[index:])
                    return value
                except json.JSONDecodeError:
                    pass
        raise original


def parse_plan(text):
    return validate_plan(parse_json(text))


def parse_qwen_pixels(text, width, height):
    plan = parse_json(text)
    if not isinstance(plan, dict) or plan.get("supported") is not True:
        raise ValueError("Instruction/scene is unsupported or target is missing")
    for key in ("object_box", "destination_box"):
        box = np.asarray(plan.get(key), dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError(f"Invalid Qwen pixel box: {key}")
        x0, y0, x1, y1 = box
        # VLM boxes are approximate: tolerate <=1% edge error, never arbitrary off-image boxes.
        if not (-0.01 * width <= x0 < x1 <= 1.01 * width and
                -0.01 * height <= y0 < y1 <= 1.01 * height):
            raise ValueError(f"Qwen pixel box outside original image: {key}")
        box = np.clip(box, 0, [width, height, width, height])
        plan[key] = (box / np.array([width, height, width, height]) * 1000).tolist()
    return validate_plan(plan)


def validate_observation(obs):
    state = np.asarray(obs["state"], dtype=np.float32)
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("Expected finite right-first state=(16,)")
    images = obs["images"]
    for key in CAMERAS:
        image = np.asarray(images[key])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"{key}: expected uint8 HWC RGB")
        if min(image.shape[:2]) < 32:
            raise ValueError(f"{key}: image is too small")
    return {"state": state, "images": {k: images[k] for k in CAMERAS}, "prompt": TASK}


def load_observation(path):
    with np.load(path, allow_pickle=False) as data:
        return validate_observation({"state": data["state"],
                                     "images": {k: data[k] for k in CAMERAS}})


def validate_actions(actions):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 16 or not len(actions) or not np.isfinite(actions).all():
        raise ValueError("Expected finite absolute actions=(T,16)")
    return actions


def box_agreement(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    smaller_area = min(np.maximum(0, a[2:] - a[:2]).prod(), np.maximum(0, b[2:] - b[:2]).prod())
    # Qwen supplies a coarse location; SAM3 supplies the final boundary.
    return float(intersection / smaller_area) if smaller_area > 0 else 0.0


def select_mask(boxes, scores, masks, target_box, threshold=0.5, min_overlap=0.5):
    boxes, scores, masks = np.asarray(boxes), np.asarray(scores), np.asarray(masks)
    if boxes.shape != (len(scores), 4) or masks.ndim != 3 or len(masks) != len(scores):
        raise ValueError("Invalid segmentation output shapes")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite segmentation output")
    candidates = [(box_agreement(box, target_box), i) for i, (box, score, mask) in
                  enumerate(zip(boxes, scores, masks, strict=True)) if score >= threshold and mask.any()]
    candidates.sort(reverse=True)
    if not candidates or candidates[0][0] < min_overlap:
        raise ValueError("No confident SAM3 mask agrees with Qwen target box")
    if len(candidates) > 1 and candidates[1][0] >= min_overlap and candidates[0][0] - candidates[1][0] < 0.05:
        raise ValueError("Ambiguous target instances; select a clearer scene")
    return candidates[0][1]


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
