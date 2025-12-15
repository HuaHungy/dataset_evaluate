import argparse
import os
import shutil
import time

import h5py
import numpy as np


def copy_specific_images_for_frame(dir_path, frame_idx):
    """
    Copy specific images for a single frame to output/agilex.

    Args:
        dir_path (str): Path to the directory with the same structure as 29471
        frame_idx (int): Frame index
    """
    # Check if dir_path exists
    if not os.path.isdir(dir_path):
        print(f"Directory {dir_path} does not exist")
        return

    files = ["head_color.jpg", "hand_left_color.jpg", "hand_right_color.jpg"]

    # Target dir
    target_dir = "output/agilex"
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
            print(f"Copied {src} to {dst}")
        else:
            print(f"File {src} not found")


def main():
    parser = argparse.ArgumentParser(
        description="Process aligned_joints.h5 and copy images"
    )
    parser.add_argument("dir_path", help="Path to the directory")
    parser.add_argument(
        "--n",
        type=int,
        default=1,
        help="Number of frames to process for images (0 to n-1)",
    )
    args = parser.parse_args()

    dir_path = args.dir_path
    h5_path = os.path.join(dir_path, "aligned_joints.h5")

    if not os.path.isfile(h5_path):
        print(f"File {h5_path} not found")
        return

    os.makedirs("output/agilex", exist_ok=True)

    start_time = time.time()
    with h5py.File(h5_path, "r") as f:
        joint_pos_all = f["state/joint/position"][: args.n]
        effector_pos_all = f["state/effector/position"][: args.n]
        if "action" in f:
            action_joint_all = f["action/joint/position"][: args.n]
            action_effector_all = f["action/effector/position"][: args.n]
        else:
            action_joint_all = None
            action_effector_all = None
            print("Action not found")

    state_list = []
    action_list = []

    for i in range(args.n):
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
        copy_specific_images_for_frame(dir_path, i)

    # Save all data
    np.savetxt("output/agilex/state.csv", np.array(state_list), delimiter=",")
    if action_list:
        np.savetxt("output/agilex/action.csv", np.array(action_list), delimiter=",")

    end_time = time.time()
    print(f"Processed {args.n} frames in {end_time - start_time:.4f} seconds")


if __name__ == "__main__":
    main()
