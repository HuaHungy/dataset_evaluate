"""Tianqin Dataset Processor

Extract state, action and images from aligned_joints.h5 file.

Usage:
python scripts/tianqin.py \
    --data_dir 转化前数据/Tianqin_A2_box_storage_part/16923 \
    --output_dir output/tianqin \
    --num_frames 10
"""

import argparse
import os
import shutil
import time

import h5py
import numpy as np


def copy_specific_images_for_frame(dir_path, frame_idx, output_dir):
    """
    Copy specific images for a single frame to output directory.

    Args:
        dir_path (str): Path to the episode directory
        frame_idx (int): Frame index
        output_dir (str): Output directory path
    """
    # Check if dir_path exists
    if not os.path.isdir(dir_path):
        print(f"Directory {dir_path} does not exist")
        return

    files = ["head_color.jpg", "hand_left_color.jpg", "hand_right_color.jpg"]

    # Target dir
    target_dir = output_dir
    os.makedirs(target_dir, exist_ok=True)

    # Source files
    source_dir = os.path.join(dir_path, "camera", str(frame_idx))
    if not os.path.isdir(source_dir):
        print(f"Source directory {source_dir} does not exist, skipping")
        return

    for file in files:
        src = os.path.join(source_dir, file)
        if os.path.isfile(src):
            dst = os.path.join(target_dir, f"{frame_idx}_{file}")
            shutil.copy(src, dst)
            # print(f"Copied {src} to {dst}")
        else:
            print(f"File {src} not found")


def main():
    parser = argparse.ArgumentParser(
        description="Process aligned_joints.h5 and copy images"
    )
    parser.add_argument(
        "--data_dir", required=True, help="Path to the episode directory"
    )
    parser.add_argument(
        "--output_dir",
        default="output/tianqin",
        help="Output directory for results (default: output/tianqin)",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=1,
        help="Number of frames to process (0 to num_frames-1)",
    )
    args = parser.parse_args()

    dir_path = args.data_dir
    h5_path = os.path.join(dir_path, "aligned_joints.h5")

    if not os.path.isfile(h5_path):
        print(f"File {h5_path} not found")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()
    with h5py.File(h5_path, "r") as f:
        joint_pos_all = f["state/robot/positions"][: args.num_frames]
        effector_pos_all = f["state/gripper/positions"][: args.num_frames]
        if "action" in f:
            action_joint_all = f["action/robot/positions"][: args.num_frames]
            action_effector_all = f["action/gripper/positions"][: args.num_frames]
        else:
            action_joint_all = None
            action_effector_all = None
            print("Action not found")

    state_list = []
    action_list = []

    for i in range(args.num_frames):
        # Extract data for this frame
        joint_pos = joint_pos_all[i]
        effector_pos = effector_pos_all[i]
        state = np.concatenate([joint_pos, effector_pos])
        state_list.append(state)

        if action_joint_all is not None:
            action_joint = action_joint_all[i]
            action_effector = action_effector_all[i]
            action = np.concatenate([action_joint, action_effector])
            action_list.append(action)

        # Copy images for this frame
        copy_specific_images_for_frame(dir_path, i, args.output_dir)

    # Save all data
    np.savetxt(
        os.path.join(args.output_dir, "state.csv"), np.array(state_list), delimiter=","
    )
    if action_list:
        np.savetxt(
            os.path.join(args.output_dir, "action.csv"),
            np.array(action_list),
            delimiter=",",
        )

    end_time = time.time()
    elapsed = end_time - start_time
    print("\nProcessing complete!")
    print(f"Processed {args.num_frames} frames in {elapsed:.3f} seconds")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
