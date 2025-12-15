"""
Process G1edu humanoid robot dataset.

This script extracts state and action data from data.json files and copies camera images.

Usage:
    python scripts/G1edu.py --data_dir 转化前数据/G1edu-u3_basket_storage_apple/episode_0005 --output_dir output/g1edu --num_frames 10

Directory structure:
    data_dir/
        data.json          # Contains state and action data
        colors/            # Camera images folder
            000000_color_0.jpg  # Head camera
            000000_color_1.jpg  # Left wrist camera
            000000_color_2.jpg  # Right wrist camera
"""

"""Usage:
python scripts/G1edu.py \
    --data_dir 转化前数据/G1edu-u3_basket_storage_apple/episode_0005 \
    --output_dir output/g1edu --num_frames 10
"""

import argparse
import json
import os
import shutil
import time

import numpy as np


def load_json_data(json_path):
    """Load data from JSON file."""
    with open(json_path, "r") as f:
        data = json.load(f)
    return data["data"]


def extract_state_data(data_list, num_frames):
    """Extract state data from JSON."""
    state_data = []

    for i, entry in enumerate(data_list[:num_frames]):
        states = entry["states"]

        # Concatenate qpos from all body parts
        state_row = []
        state_row.extend(states["left_arm"]["qpos"])
        state_row.extend(states["right_arm"]["qpos"])
        state_row.extend(states["left_hand"]["qpos"])
        state_row.extend(states["right_hand"]["qpos"])

        state_data.append(state_row)

    return np.array(state_data)


def extract_action_data(data_list, num_frames):
    """Extract action data from JSON."""
    action_data = []

    for i, entry in enumerate(data_list[:num_frames]):
        actions = entry["actions"]

        # Concatenate qpos from all body parts
        action_row = []
        action_row.extend(actions["left_arm"]["qpos"])
        action_row.extend(actions["right_arm"]["qpos"])
        action_row.extend(actions["left_hand"]["qpos"])
        action_row.extend(actions["right_hand"]["qpos"])

        action_data.append(action_row)

    return np.array(action_data)


def copy_images(data_dir, data_list, output_dir, num_frames):
    """Copy camera images to output directory."""
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    camera_names = ["head", "left_wrist", "right_wrist"]
    camera_keys = ["color_0", "color_1", "color_2"]

    image_count = 0
    for entry in data_list[:num_frames]:
        colors = entry["colors"]
        for cam_name, cam_key in zip(camera_names, camera_keys):
            if cam_key in colors:
                src_file = os.path.join(data_dir, colors[cam_key])
                if os.path.exists(src_file):
                    dst_file = os.path.join(
                        images_dir, f"{image_count:06d}_{cam_name}.jpg"
                    )
                    shutil.copy2(src_file, dst_file)
                    image_count += 1


def main():
    parser = argparse.ArgumentParser(description="Process G1edu dataset")
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path to episode directory containing data.json and colors/",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for processed data",
    )
    parser.add_argument(
        "--num_frames", type=int, default=10, help="Number of frames to extract"
    )

    args = parser.parse_args()

    start_time = time.time()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load JSON data
    json_path = os.path.join(args.data_dir, "data.json")
    data_list = load_json_data(json_path)

    # Extract state and action data
    state_data = extract_state_data(data_list, args.num_frames)
    action_data = extract_action_data(data_list, args.num_frames)

    # Save to CSV
    state_csv = os.path.join(args.output_dir, "state.csv")
    action_csv = os.path.join(args.output_dir, "action.csv")

    np.savetxt(state_csv, state_data, delimiter=",", fmt="%.6f")
    np.savetxt(action_csv, action_data, delimiter=",", fmt="%.6f")

    # Copy images
    copy_images(args.data_dir, data_list, args.output_dir, args.num_frames)

    elapsed = time.time() - start_time

    print(f"Processing complete! Time: {elapsed:.3f}s")
    print(
        f"State: {len(state_data)} samples, Action: {len(action_data)} samples, Images: {args.num_frames * 3}"
    )
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
