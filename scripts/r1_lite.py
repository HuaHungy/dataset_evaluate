"""R1 Lite Dataset Processor

Extract state, action and images from ROS bag file.

Usage:
python scripts/r1_lite.py \
    --bag_file 转化前数据/R1_Lite_stack_baskets/RB250527007_20250715181445224_RAW.bag \
    --output_dir output/r1_lite \
    --num_frames 10

Install dependencies:
pip install rosbags
"""

import argparse
import io
import os
import time

import numpy as np
from PIL import Image

try:
    from pathlib import Path

    from rosbags.highlevel import AnyReader

    rosbags_available = True
except ImportError:
    rosbags_available = False
    print("Warning: rosbags not installed. Install with: pip install rosbags")


def extract_state_data(msg):
    """Extract state data from feedback message (uses position field)."""
    if hasattr(msg, "position"):
        return np.array(msg.position)
    elif hasattr(msg, "data"):
        return np.array(msg.data)
    return None


def extract_action_data(msg):
    """Extract action data from control message (uses p_des field)."""
    if hasattr(msg, "p_des"):
        return np.array(msg.p_des)
    elif hasattr(msg, "position"):
        return np.array(msg.position)
    elif hasattr(msg, "data"):
        return np.array(msg.data)
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Process ROS bag file and extract images for R1 Lite"
    )
    parser.add_argument("--bag_file", required=True, help="Path to the ROS bag file")
    parser.add_argument(
        "--output_dir",
        default="output/r1_lite",
        help="Output directory for results (default: output/r1_lite)",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=None,
        help="Number of frames to process (default: all frames)",
    )
    args = parser.parse_args()

    if not rosbags_available:
        print("Error: rosbags library is required. Install with: pip install rosbags")
        return

    if not os.path.isfile(args.bag_file):
        print(f"File {args.bag_file} not found")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()

    # Define topic names
    state_topics = {
        "feedback_arm_left": "/hdas/feedback_arm_left",
        "feedback_arm_right": "/hdas/feedback_arm_right",
        "feedback_gripper_left": "/hdas/feedback_gripper_left",
        "feedback_gripper_right": "/hdas/feedback_gripper_right",
    }

    action_topics = {
        "control_arm_left": "/motion_control/control_arm_left",
        "control_arm_right": "/motion_control/control_arm_right",
        "control_gripper_left": "/motion_control/control_gripper_left",
        "control_gripper_right": "/motion_control/control_gripper_right",
    }

    image_topics = {
        "camera_head": "/hdas/camera_head/left_raw/image_raw_color/compressed",
        "camera_wrist_left": "/hdas/camera_wrist_left/color/image_raw/compressed",
        "camera_wrist_right": "/hdas/camera_wrist_right/color/image_raw/compressed",
    }

    # Data storage
    state_data = {key: [] for key in state_topics.keys()}
    action_data = {key: [] for key in action_topics.keys()}
    image_data = {key: [] for key in image_topics.keys()}

    print(f"Reading bag file: {args.bag_file}")

    with AnyReader([Path(args.bag_file)]) as reader:
        typestore = reader.typestore

        message_count = 0
        target_frames = args.num_frames if args.num_frames else float("inf")

        # Check if we have enough data
        def has_enough_data():
            if args.num_frames is None:
                return False
            min_images = min([len(v) for v in image_data.values()], default=0)
            return min_images >= target_frames

        for connection, timestamp, rawdata in reader.messages():
            # Stop if we have enough image frames
            if has_enough_data():
                break

            topic = connection.topic

            # Deserialize message
            try:
                msg = typestore.deserialize_ros1(rawdata, connection.msgtype)
            except Exception as e:
                if message_count < 5:
                    print(f"Warning: Failed to deserialize {topic}: {e}")
                continue

            # Extract state data from feedback topics
            for key, topic_name in state_topics.items():
                if topic == topic_name:
                    joint_data = extract_state_data(msg)
                    if joint_data is not None:
                        state_data[key].append(joint_data)

            # Extract action data from control topics (uses p_des)
            for key, topic_name in action_topics.items():
                if topic == topic_name:
                    joint_data = extract_action_data(msg)
                    if joint_data is not None:
                        action_data[key].append(joint_data)

            # Extract image data
            for key, topic_name in image_topics.items():
                if topic == topic_name:
                    if len(image_data[key]) < target_frames:
                        if hasattr(msg, "data"):
                            image_data[key].append(np.array(msg.data, dtype=np.uint8))

            message_count += 1

    # Align data by taking minimum length
    min_state_length = min(
        [len(v) for v in state_data.values() if len(v) > 0], default=0
    )
    min_action_length = min(
        [len(v) for v in action_data.values() if len(v) > 0], default=0
    )
    min_image_length = min(
        [len(v) for v in image_data.values() if len(v) > 0], default=0
    )

    # Combine state data (concatenate all values)
    if min_state_length > 0:
        state_list = []
        for i in range(min_state_length):
            row = []
            for key in state_topics.keys():
                if i < len(state_data[key]):
                    row.extend(state_data[key][i])
            state_list.append(row)

        state_array = np.array(state_list)
        np.savetxt(
            os.path.join(args.output_dir, "state.csv"), state_array, delimiter=","
        )

    # Combine action data
    if min_action_length > 0:
        action_list = []
        for i in range(min_action_length):
            row = []
            for key in action_topics.keys():
                if i < len(action_data[key]):
                    row.extend(action_data[key][i])
            action_list.append(row)

        action_array = np.array(action_list)
        np.savetxt(
            os.path.join(args.output_dir, "action.csv"), action_array, delimiter=","
        )

    # Save images
    images_saved = 0
    for camera_name, images in image_data.items():
        num_to_save = min(
            len(images), args.num_frames if args.num_frames else len(images)
        )
        for i in range(num_to_save):
            try:
                # Decode JPEG from compressed data
                img_bytes = images[i].tobytes()
                img = Image.open(io.BytesIO(img_bytes))
                output_path = os.path.join(args.output_dir, f"{i}_{camera_name}.jpg")
                img.save(output_path, "JPEG", quality=95)
                images_saved += 1
            except Exception as e:
                print(f"Error saving image {i} from {camera_name}: {e}")

    end_time = time.time()
    elapsed = end_time - start_time

    print(f"\nProcessing complete! Time: {elapsed:.3f}s")
    print(
        f"State: {min_state_length} samples, Action: {min_action_length} samples, Images: {images_saved}"
    )
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
