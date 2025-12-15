"""
MMK Dataset Processor

Extract images and state/action data from MMK2 dataset format.

Usage:
python scripts/mmk.py \
    --data_dir /home/user/dataset_evaluate/转化前数据/AIRBOT_MMK2_medicine_bottle_storage/episode_0 \
    --output_dir output/mmk \
    --num_images 50
"""

import argparse
import csv
import glob
import os
import shutil
import time

try:
    import bson
except ImportError:
    bson = None


def load_bson_file(bson_path):
    """Load BSON file and return parsed data."""
    if bson is None:
        raise RuntimeError(
            "bson library is required. Install with: pip install pymongo"
        )

    with open(bson_path, "rb") as f:
        data = bson.decode(f.read())
    return data


def extract_timeseries_data(data_dict, key_path):
    """
    Extract time series data from nested dict structure.

    Args:
        data_dict: The data dictionary from BSON
        key_path: Path like "/observation/left_arm/pose"

    Returns:
        List of records with timestamp and data fields
    """
    if key_path not in data_dict:
        print(f"Warning: {key_path} not found in data")
        return []

    return data_dict[key_path]


def flatten_data_field(data_field):
    """Flatten nested data structure to a single-level dict."""
    result = {}

    if isinstance(data_field, dict):
        for k, v in data_field.items():
            if isinstance(v, (list, tuple)):
                for i, val in enumerate(v):
                    result[f"{k}_{i}"] = val
            else:
                result[k] = v
    elif isinstance(data_field, (list, tuple)):
        for i, val in enumerate(data_field):
            result[f"value_{i}"] = val
    else:
        result["value"] = data_field

    return result


def process_state_data(data_dict):
    """
    Extract state data from observation paths.

    Returns:
        List of flattened records
    """
    state_paths = [
        "/observation/left_arm/pose",
        "/observation/right_arm/pose",
        "/observation/left_arm/joint_state",
        "/observation/right_arm/joint_state",
    ]

    # Collect all data with timestamps
    all_records = []

    for path in state_paths:
        timeseries = extract_timeseries_data(data_dict, path)

        for record in timeseries:
            timestamp = record.get("t", 0)
            data = record.get("data", {})

            # Flatten the data
            flat_data = flatten_data_field(data)

            # Add prefix based on path
            path_parts = path.split("/")
            prefix = "_".join(
                [p for p in path_parts if p]
            )  # e.g., "observation_left_arm_pose"

            row = {"timestamp": timestamp, "source": path}
            for k, v in flat_data.items():
                row[f"{prefix}_{k}"] = v

            all_records.append(row)

    # Sort by timestamp
    all_records.sort(key=lambda x: x["timestamp"])

    return all_records


def process_action_data(data_dict):
    """
    Extract action data from action paths.

    Returns:
        List of flattened records
    """
    action_paths = ["/action/left_arm/joint_state", "/action/right_arm/joint_state"]

    # Collect all data with timestamps
    all_records = []

    for path in action_paths:
        timeseries = extract_timeseries_data(data_dict, path)

        for record in timeseries:
            timestamp = record.get("t", 0)
            data = record.get("data", {})

            # Flatten the data
            flat_data = flatten_data_field(data)

            # Add prefix based on path
            path_parts = path.split("/")
            prefix = "_".join(
                [p for p in path_parts if p]
            )  # e.g., "action_left_arm_joint_state"

            row = {"timestamp": timestamp, "source": path}
            for k, v in flat_data.items():
                row[f"{prefix}_{k}"] = v

            all_records.append(row)

    # Sort by timestamp
    all_records.sort(key=lambda x: x["timestamp"])

    return all_records


def write_csv(records, output_path):
    """Write records to CSV file."""
    if not records:
        print(f"No data to write to {output_path}")
        return

    # Get all unique keys
    all_keys = set()
    for record in records:
        all_keys.update(record.keys())

    # Sort keys with timestamp first
    fieldnames = ["timestamp", "source"] + sorted(
        [k for k in all_keys if k not in ["timestamp", "source"]]
    )

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    print(f"Wrote {len(records)} records to {output_path}")


def copy_images(data_dir, output_dir, num_images):
    """
    Copy first n images from camera folders to output directory.

    Args:
        data_dir: Source directory containing camera folders
        output_dir: Destination directory
        num_images: Number of images to copy from each camera
    """
    camera_folders = ["camera_head", "camera_left_wrist", "camera_right_wrist"]

    total_copied = 0

    for camera in camera_folders:
        camera_path = os.path.join(data_dir, camera)

        if not os.path.exists(camera_path):
            print(f"Warning: Camera folder not found: {camera_path}")
            continue

        # Find all jpg files
        jpg_files = sorted(glob.glob(os.path.join(camera_path, "*.jpg")))

        # Take first n images
        images_to_copy = jpg_files[:num_images]

        print(f"Copying {len(images_to_copy)} images from {camera}")

        for img_path in images_to_copy:
            filename = os.path.basename(img_path)
            # Add camera name prefix to avoid filename conflicts
            dest_filename = f"{camera}_{filename}"
            dest_path = os.path.join(output_dir, dest_filename)

            shutil.copy2(img_path, dest_path)
            total_copied += 1

    print(f"Total images copied: {total_copied}")


def main():
    parser = argparse.ArgumentParser(description="Process MMK2 dataset")
    parser.add_argument("--data_dir", required=True, help="Path to episode directory")
    parser.add_argument(
        "--output_dir", required=True, help="Output directory for results"
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=10,
        help="Number of images to extract from each camera",
    )
    parser.add_argument(
        "--bson_name", default=None, help="BSON filename (default: uses directory name)"
    )

    args = parser.parse_args()

    t0 = time.perf_counter()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Determine BSON file name
    if args.bson_name:
        bson_filename = args.bson_name
    else:
        # Use directory name as BSON filename
        dir_name = os.path.basename(os.path.normpath(args.data_dir))
        bson_filename = f"{dir_name}.bson"

    bson_path = os.path.join(args.data_dir, bson_filename)

    if not os.path.exists(bson_path):
        print(f"Error: BSON file not found: {bson_path}")
        return

    print(f"Loading BSON file: {bson_path}")
    bson_data = load_bson_file(bson_path)

    # Extract data dict (assuming it's under 'data' key based on the JSON structure)
    data_dict = bson_data.get("data", {})

    if not data_dict:
        print("Warning: No 'data' field found in BSON file")
        data_dict = bson_data

    # Process state data
    print("Processing state data...")
    state_records = process_state_data(data_dict)
    state_csv_path = os.path.join(args.output_dir, "state.csv")
    write_csv(state_records, state_csv_path)

    # Process action data
    print("Processing action data...")
    action_records = process_action_data(data_dict)
    action_csv_path = os.path.join(args.output_dir, "action.csv")
    write_csv(action_records, action_csv_path)

    # Copy images
    print(f"Copying images (first {args.num_images} from each camera)...")
    copy_images(args.data_dir, args.output_dir, args.num_images)

    t1 = time.perf_counter()
    elapsed = t1 - t0

    print(f"\nProcessing complete! Output saved to: {args.output_dir}")
    print(f"Total time: {elapsed:.3f}s")
    print(f"State records: {len(state_records)}, Action records: {len(action_records)}")


if __name__ == "__main__":
    main()
