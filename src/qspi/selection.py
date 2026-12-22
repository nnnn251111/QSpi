"""Select diverse representatives after the audit's keyframe review."""
import argparse
import json
from pathlib import Path

import numpy as np


def select(audit, features, train_count=70, validation_count=10):
    rows = audit["rows"]
    eligible = [i for i, r in enumerate(rows) if not r["numeric_issues"] and
                r["visual_review"] == "keyframes_pass"]
    if len(eligible) < train_count + validation_count:
        raise ValueError("Not enough reviewed eligible episodes")
    # One representative per conservative duplicate group; prefer lower tracking error.
    reps = {}
    for i in eligible:
        group = rows[i]["duplicate_group"]
        if group not in reps or rows[i]["tracking_rmse_rad"] < rows[reps[group]]["tracking_rmse_rad"]:
            reps[group] = i
    candidates = sorted(reps.values())
    d = features["distance"].copy()
    np.fill_diagonal(d, 0)
    chosen = [min(candidates, key=lambda i: rows[i]["tracking_rmse_rad"])]
    while len(chosen) < min(train_count + validation_count, len(candidates)):
        remaining = [i for i in candidates if i not in chosen]
        chosen.append(max(remaining, key=lambda i: (float(np.min(d[i, chosen])), -rows[i]["episode_index"])))
    if len(chosen) < train_count + validation_count:
        raise ValueError("Not enough distinct groups; lower the selection budget")
    # Spread validation through the coverage ordering, keeping entire groups together.
    valid = set(chosen[7::8][:validation_count])
    if len(valid) != validation_count:
        valid = set(chosen[-validation_count:])
    train = set(chosen) - valid
    selected_groups = {rows[i]["duplicate_group"]: i for i in chosen}
    for i, row in enumerate(rows):
        if i in train:
            split, reason = "train", "diverse_scene_and_trajectory_representative"
        elif i in valid:
            split, reason = "validation", "held_out_group_no_training_leakage"
        elif i not in eligible:
            split, reason = "exclude", "quality_review_failed"
        elif row["duplicate_group"] in selected_groups:
            split, reason = "reserve", "same_duplicate_group_as_selected_representative"
        else:
            split, reason = "reserve", "lower_marginal_coverage_within_80_episode_budget"
        row.update(split=split, selection_reason=reason)
    return audit | {"selection_status": "complete", "selection_method":
        "conservative duplicate components then farthest-first visual/action coverage; 70 train / 10 validation",
        "splits": {s: [r["episode_index"] for r in rows if r["split"] == s]
                   for s in ("train", "validation", "reserve", "exclude")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    audit = json.loads(args.audit.read_text())
    review = json.loads(args.review.read_text())
    for row in audit["rows"]:
        row["visual_review"] = review.get(str(row["episode_index"]), "pending")
    result = select(audit, np.load(args.audit.with_name("features.npz"), allow_pickle=False))
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
