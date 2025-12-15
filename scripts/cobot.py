import argparse
import os
import time

import h5py
import numpy as np
from get_frame import extract_specific_frame

"""
python scripts/cobot.py \
    --data_dir 转化前数据/Cobot_Magic_cap_the_pen_a/311 \
    --output_dir output/cobot \
    --num_frames 10
"""


def main():
    parser = argparse.ArgumentParser(
        description="Process HDF5 and extract video frames for Cobot"
    )
    parser.add_argument(
        "--data_dir", required=True, help="Path to the episode directory"
    )
    parser.add_argument(
        "--output_dir",
        default="output/cobot",
        help="Output directory for results (default: output/cobot)",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=1,
        help="Number of frames to process (0 to num_frames-1)",
    )
    args = parser.parse_args()

    dir_path = args.data_dir
    dir_name = os.path.basename(dir_path)
    h5_path = os.path.join(dir_path, f"{dir_name}.hdf5")

    if not os.path.isfile(h5_path):
        print(f"File {h5_path} not found")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()
    with h5py.File(h5_path, "r") as f:
        state_all = f["qpos"][: args.num_frames]
        action_all = f["action"][: args.num_frames]

    # Save data
    np.savetxt(os.path.join(args.output_dir, "state.csv"), state_all, delimiter=",")
    np.savetxt(os.path.join(args.output_dir, "action.csv"), action_all, delimiter=",")

    # Video files
    video_files = [
        f"{dir_name}_cam_high.mp4",
        f"{dir_name}_cam_left_wrist.mp4",
        f"{dir_name}_cam_right_wrist.mp4",
    ]
    video_names = ["high", "left_wrist", "right_wrist"]

    for i in range(args.num_frames):
        for video_file, name in zip(video_files, video_names):
            video_path = os.path.join(dir_path, video_file)
            if os.path.isfile(video_path):
                output_path = os.path.join(args.output_dir, f"{i}_{name}.jpg")
                extract_specific_frame(video_path, i, output_path)
            else:
                print(f"Video file {video_path} not found")

    end_time = time.time()
    print(f"Processed {args.num_frames} frames in {end_time - start_time:.3f} seconds")


if __name__ == "__main__":
    main()
