"""Leju Dataset Processor

Usage:
python scripts/leju.py \
    --data_dir 转化前数据/leju_robot_part_placement/00b185f3-67fa-41a8-90f0-1b9d14176f94 \
    --output_dir output/leju \
    --num_frames 10
"""

import argparse
import os
import time

import h5py
import numpy as np
from get_frame import extract_specific_frame


def main():
    parser = argparse.ArgumentParser(
        description="Process HDF5 and extract video frames for Leju"
    )
    parser.add_argument(
        "--data_dir", required=True, help="Path to the episode directory"
    )
    parser.add_argument(
        "--output_dir",
        default="output/leju",
        help="Output directory for results (default: output/leju)",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=1,
        help="Number of frames to process (0 to num_frames-1)",
    )
    args = parser.parse_args()

    dir_path = args.data_dir
    h5_path = os.path.join(dir_path, "proprio_stats", "proprio_stats.hdf5")

    if not os.path.isfile(h5_path):
        print(f"File {h5_path} not found")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()
    with h5py.File(h5_path, "r") as f:
        joint_pos_all = f["state/joint/position"][: args.num_frames]
        effector_pos_all = f["/state/effector/position(dexhand)"][: args.num_frames]
        state_all = np.concatenate([joint_pos_all, effector_pos_all], axis=1)

        action_joint_all = f["action/joint/position"][: args.num_frames]
        action_effector_all = f["/action/effector/position(dexhand)"][: args.num_frames]
        action_all = np.concatenate([action_joint_all, action_effector_all], axis=1)

    # Save data
    np.savetxt(os.path.join(args.output_dir, "state.csv"), state_all, delimiter=",")
    np.savetxt(os.path.join(args.output_dir, "action.csv"), action_all, delimiter=",")

    # Video files
    video_files = ["head_cam_h.mp4", "wrist_cam_l.mp4", "wrist_cam_r.mp4"]
    video_names = ["head", "wrist_l", "wrist_r"]

    for i in range(args.num_frames):
        for video_file, name in zip(video_files, video_names):
            video_path = os.path.join(dir_path, "camera", "video", video_file)
            if os.path.isfile(video_path):
                output_path = os.path.join(args.output_dir, f"{i}_{name}.jpg")
                extract_specific_frame(video_path, i, output_path)
            else:
                print(f"Video file {video_path} not found")

    end_time = time.time()
    print(f"Processed {args.num_frames} frames in {end_time - start_time:.3f} seconds")


if __name__ == "__main__":
    main()
