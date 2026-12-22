"""Read-only episode audit and reproducible distractor-only selection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def phases(actions):
    grip = actions[:, 7]
    closed = np.flatnonzero(grip < (grip.min() + grip.max()) / 2)
    if not len(closed):
        return np.linspace(0, len(actions) - 1, 5).astype(int)
    close, release = int(closed[0]), min(int(closed[-1]) + 1, len(actions) - 1)
    return np.array([0, close, (close + release) // 2, release, len(actions) - 1])


def video_audit(path, n, indices):
    import av
    frames, descriptors, hashes = {}, [], []
    sample = set(np.linspace(0, n - 1, 16).astype(int))
    count, longest, run, previous = 0, 0, 0, None
    with av.open(str(path)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            rgb = frame.to_ndarray(format="rgb24")
            digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            run = run + 1 if digest == previous else 1
            previous, longest = digest, max(longest, run)
            hashes.append(digest)
            if i in indices:
                frames[i] = Image.fromarray(rgb)
            if i in sample:
                # The wrist and central table region both enter duplicate comparisons.
                image = Image.fromarray(rgb)
                descriptors.append(np.asarray(image.resize((32, 24)), np.float32).ravel() / 255)
            count += 1
    if count != n or len(descriptors) != len(sample):
        raise ValueError(f"Video/frame table mismatch: {path}: {count} != {n}")
    return frames, np.concatenate(descriptors), dict(decoded_frames=count,
        unique_frames=len(set(hashes)), longest_frozen_frames=longest,
        decoded_sha256=hashlib.sha256("".join(hashes).encode()).hexdigest())


def duplicates(rows, descriptors, trajectories):
    n = len(rows)
    parents = list(range(n))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    pairs = []
    distance = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i):
            image_mae = float(np.mean(np.abs(descriptors[i] - descriptors[j])))
            joint_rms = float(np.sqrt(np.mean((trajectories[i][:, :7] - trajectories[j][:, :7]) ** 2)))
            grip_mae = float(np.mean(np.abs(trajectories[i][:, 7] - trajectories[j][:, 7])))
            ratio = min(rows[i]["frames"], rows[j]["frames"]) / max(rows[i]["frames"], rows[j]["frames"])
            exact = rows[i]["content_sha256"] == rows[j]["content_sha256"]
            # shortcut: conservative whole-sequence proxy, tighten using object masks if duplicates survive review.
            near = image_mae < .025 and joint_rms < .035 and grip_mae < .0015 and ratio > .9
            distance[i, j] = distance[j, i] = image_mae / .025 + joint_rms / .035 + grip_mae / .0015
            pairs.append(dict(a=rows[i]["episode_index"], b=rows[j]["episode_index"],
                image_mae=image_mae, joint_rms_rad=joint_rms, gripper_mae=grip_mae,
                duration_ratio=ratio, exact=exact, duplicate=bool(exact or near)))
            if exact or near:
                parents[root(i)] = root(j)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values()), sorted(pairs, key=lambda x:x["image_mae"]/.025 + x["joint_rms_rad"]/.035), distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    args.output.mkdir(parents=True, exist_ok=False)
    info = json.loads((args.dataset / "meta/info.json").read_text())
    conversion = json.loads((args.dataset / "meta/mcap_conversion.json").read_text())
    episodes = [json.loads(s) for s in (args.dataset / "meta/episodes.jsonl").read_text().splitlines()]
    rows, desc, traj, cards = [], [], [], []
    for source_index, source in enumerate(conversion["episodes"]):
        if "/with_tomato_sheguo/" not in source["source"]:
            continue
        record = episodes[source_index]
        eid, n = record["episode_index"], record["length"]
        keys = dict(episode_index=eid, episode_chunk=eid // info["chunks_size"])
        table = pq.read_table(args.dataset / info["data_path"].format(**keys))
        a = np.array(table["action"].to_pylist(), dtype=np.float64)
        s = np.array(table["observation.state"].to_pylist(), dtype=np.float64)
        t = np.array(table["timestamp"].to_pylist(), dtype=np.float64).ravel()
        checks = []
        if a.shape != (n, 8) or s.shape != (n, 8) or not np.isfinite(a).all() or not np.isfinite(s).all():
            checks.append("invalid_state_or_action")
        if not np.allclose(t, np.arange(n) / 30, atol=1e-4):
            checks.append("timestamp_not_30hz")
        if np.ptp(a[:, 7]) < .003:
            checks.append("missing_gripper_cycle")
        indices = phases(a)
        all_desc, camera_stats, camera_frames = [], {}, {}
        for camera in ("head_left", "wrist_right"):
            key = "observation.images." + camera
            path = args.dataset / info["video_path"].format(**keys, video_key=key)
            frames, feature, stat = video_audit(path, n, indices)
            all_desc.append(feature)
            camera_stats[camera] = stat
            camera_frames[camera] = frames
            if stat["longest_frozen_frames"] > 30:
                checks.append(camera + "_frozen_over_1s")
        if len(set(table["frame_index"].to_pylist())) != n:
            checks.append("duplicate_frame_index")
        row = dict(episode_index=eid, source=source["source"], frames=n,
            phase_frames=indices.tolist(), numeric_issues=checks, cameras=camera_stats,
            max_joint_step=float(np.max(np.abs(np.diff(a[:, :7], axis=0)))),
            tracking_rmse_rad=float(np.sqrt(np.mean((a[:, :7] - s[:, :7])**2))),
            visual_review="pending", split="pending")
        row["content_sha256"] = hashlib.sha256(a.tobytes() + s.tobytes() +
            "".join(x["decoded_sha256"] for x in camera_stats.values()).encode()).hexdigest()
        card = Image.new("RGB", (320*5, 270), "#16232b")
        draw = ImageDraw.Draw(card)
        draw.text((8, 3), f"ID {eid} / {Path(source['source']).name} / {n}f / issues {checks}", fill="white")
        for j, index in enumerate(indices):
            for k, camera in enumerate(("head_left", "wrist_right")):
                card.paste(camera_frames[camera][index].resize((320, 120)), (j*320, 20+k*120))
            draw.text((j*320+4, 259), str(int(index)), fill="white")
        card.save(args.output / f"episode_{eid:06d}.jpg", quality=94)
        cards.append(card)
        rows.append(row)
        desc.append(np.concatenate(all_desc))
        traj.append(np.stack([np.interp(np.linspace(0, n-1, 64), np.arange(n), a[:, k]) for k in range(8)], 1))
        print("AUDIT", eid, n, checks, flush=True)
    groups, pairs, distance = duplicates(rows, desc, traj)
    for gid, group in enumerate(groups):
        for i in group:
            rows[i]["duplicate_group"] = gid
    for page in range((len(cards)+9)//10):
        sheet = Image.new("RGB", (1600, 2700), "#16232b")
        for j, card in enumerate(cards[page*10:(page+1)*10]):
            sheet.paste(card, (0, j*270))
        sheet.save(args.output / f"sheet_{page:02d}.jpg", quality=94)
    dump(args.output / "audit.json", dict(source_dataset=str(args.dataset),
        source_info_sha256=hashlib.sha256((args.dataset/'meta/info.json').read_bytes()).hexdigest(),
        rows=rows, excluded_by_user=99, duplicate_groups=[[rows[i]["episode_index"] for i in g] for g in groups],
        pair_thresholds=dict(image_mae=.025,joint_rms_rad=.035,gripper_mae=.0015,duration_ratio=.9),
        nearest_pairs=pairs[:100], selection_status="awaiting_visual_review"))
    np.savez_compressed(args.output / "features.npz", descriptors=np.array(desc), trajectories=np.array(traj), distance=distance)


if __name__ == "__main__":
    main()
