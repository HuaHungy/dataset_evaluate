"""

python scripts/evaluate_RoboCOIN.py \
--dataset_root 转化前数据/AIRBOT_MMK2_medicine_bottle_storage \
--output_dir output/mmk2 \
--num_frames 50

"""

import argparse
import glob
import json
import os

import numpy as np

try:
    import pyarrow.parquet as pq
except Exception:
    pq = None

try:
    import pandas as pd
except Exception:
    pd = None

from video_loder import extract_specific_frame


def list_parquet_files(root):
    return sorted(glob.glob(os.path.join(root, "data", "chunk-*", "episode_*.parquet")))


def load_feature_names(root):
    p = os.path.join(root, "meta", "info.json")
    if not os.path.exists(p):
        return {}
    with open(p, "r", encoding="utf-8") as f:
        info = json.load(f)
    out = {}
    feats = info.get("features", {})
    for k, v in feats.items():
        n = v.get("names")
        out[k] = n
    return out


def read_first_row(file):
    if pd is not None:
        df = pd.read_parquet(file)
        return df.iloc[0].to_dict()
    if pq is not None:
        t = pq.read_table(file)
        rb = t.slice(0, 1).to_pydict()
        out = {}
        for k, vals in rb.items():
            if len(vals) > 0:
                out[k] = vals[0]
        return out
    raise RuntimeError("Requires pandas or pyarrow")


def read_rows(file, count):
    if pd is not None:
        df = pd.read_parquet(file)
        return df.iloc[: (count or len(df))].to_dict(orient="records")
    if pq is not None:
        t = pq.read_table(file)
        n = t.num_rows if count is None else min(count, t.num_rows)
        rb = t.slice(0, n).to_pydict()
        cols = list(rb.keys())
        return [{c: rb[c][i] for c in cols} for i in range(n)]
    raise RuntimeError("Requires pandas or pyarrow")


def normalize_value(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def flatten_row(row, names_map):
    out = {}
    for k, v in row.items():
        v = normalize_value(v)
        if isinstance(v, (list, tuple)):
            names = names_map.get(k)
            if names and len(names) == len(v):
                for i, name in enumerate(names):
                    out[f"{k}.{name}"] = v[i]
            else:
                for i, val in enumerate(v):
                    out[f"{k}_{i}"] = val
        else:
            out[k] = v
    return out


def build_desired_columns(names_map):
    state_names = names_map.get("observation.state") or []
    action_names = names_map.get("action") or []
    filt = lambda ns, prefix: [
        f"{prefix}.{n}" for n in ns if ("joint_" in n or "gripper_open" in n)
    ]
    return filt(state_names, "observation.state"), filt(action_names, "action")


def write_csv(rows, path):
    if not rows:
        return
    if pd is not None:
        pd.DataFrame(rows).to_csv(path, index=False)
        return
    import csv

    keys = sorted(set().union(*[r.keys() for r in rows]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def build_video_paths(dataset_root, episode_file, camera_keys):
    rel = os.path.relpath(episode_file, dataset_root)
    parts = rel.split(os.sep)
    chunk = parts[1] if len(parts) >= 3 else None
    base = os.path.splitext(os.path.basename(episode_file))[0]
    paths = []
    if chunk:
        for k in camera_keys:
            pattern = os.path.join(dataset_root, "videos", chunk, k, f"{base}.*")
            matches = sorted(glob.glob(pattern))
            if matches:
                mp4s = [m for m in matches if m.lower().endswith(".mp4")]
                paths.append((k, mp4s[0] if mp4s else matches[0]))
    return paths


def main():
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset_root", default="/home/kemove/dataset_evaluate/example/CoRobot"
    )
    ap.add_argument("--output_state_csv", default="first_frames_state.csv")
    ap.add_argument("--output_action_csv", default="first_frames_action.csv")
    ap.add_argument("--sample_file")
    ap.add_argument("--num_episodes", type=int, default=1)
    ap.add_argument("--output_dir")
    ap.add_argument("--num_frames", type=int, default=1)
    args = ap.parse_args()
    t0 = time.perf_counter()
    names_map = load_feature_names(args.dataset_root)
    state_cols, action_cols = build_desired_columns(names_map)
    files = (
        [args.sample_file]
        if args.sample_file
        else list_parquet_files(args.dataset_root)
    )
    files = (
        files[: (args.num_episodes or len(files))] if not args.sample_file else files
    )
    state_rows = []
    action_rows = []
    for file in files:
        cnt = args.num_frames or 1
        for r in read_rows(file, cnt):
            flat = flatten_row(r, names_map)
            state_rows.append({k: flat.get(k) for k in state_cols})
            action_rows.append({k: flat.get(k) for k in action_cols})
    out_dir = args.output_dir or os.path.join(
        args.dataset_root, "exports", time.strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(out_dir, exist_ok=True)
    camera_keys = [k for k in names_map.keys() if k.startswith("observation.images.")]
    if not camera_keys:
        camera_keys = [
            "observation.images.cam_high_rgb",
            "observation.images.cam_left_wrist_rgb",
            "observation.images.cam_right_wrist_rgb",
        ]
    images_saved = 0
    missing = 0
    for file in files:
        paths = build_video_paths(args.dataset_root, file, camera_keys)
        missing += len(camera_keys) - len(paths)
        for key, vpath in paths:
            base = os.path.splitext(os.path.basename(vpath))[0]
            for i in range(args.num_frames or 1):
                out_img = os.path.join(out_dir, f"{base}_{key}_frame{i}.jpg")
                extract_specific_frame(vpath, i, out_img)
            images_saved += args.num_frames or 1
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, os.path.basename(args.output_state_csv))
    action_path = os.path.join(out_dir, os.path.basename(args.output_action_csv))
    write_csv(state_rows, state_path)
    write_csv(action_rows, action_path)
    t1 = time.perf_counter()
    t = t1 - t0
    print(
        f"Processed {len(files)} episodes in {t:.3f}s. Images saved: {images_saved}, missing: {missing}."
    )


if __name__ == "__main__":
    main()
