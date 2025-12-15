"""RMC Dataset Processor

Extract state, action and images from HDF5 file.

Usage:
python scripts/rmc.py \
    --hdf5_file 转化前数据/RMC-AIDA-L_basket_storage_banana/episode_0.hdf5 \
    --output_dir output/rmc \
    --num_frames 10
"""

import argparse
import io
import os
import time

import h5py
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(
        description="Process HDF5 and extract images for RMC"
    )
    parser.add_argument("--hdf5_file", required=True, help="Path to the HDF5 file")
    parser.add_argument(
        "--output_dir",
        default="output/rmc",
        help="Output directory for results (default: output/rmc)",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=1,
        help="Number of frames to process (0 to num_frames-1)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.hdf5_file):
        print(f"File {args.hdf5_file} not found")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()

    with h5py.File(args.hdf5_file, "r") as f:
        # Extract state data (qpos)
        state_all = f["/observations/qpos"][: args.num_frames]

        # Extract action data
        action_all = f["/action"][: args.num_frames]

        # Save CSV files
        np.savetxt(os.path.join(args.output_dir, "state.csv"), state_all, delimiter=",")
        np.savetxt(
            os.path.join(args.output_dir, "action.csv"), action_all, delimiter=","
        )

        # Extract images from HDF5
        camera_paths = {
            "cam_high": "/observations/images/cam_high",
            "cam_left_wrist": "/observations/images/cam_left_wrist",
            "cam_right_wrist": "/observations/images/cam_right_wrist",
        }

        images_saved = 0
        for camera_name, camera_path in camera_paths.items():
            if camera_path not in f:
                print(f"Warning: {camera_path} not found in HDF5 file")
                continue

            images_data = f[camera_path][: args.num_frames]
            print(
                f"Image data shape for {camera_name}: {images_data.shape}, dtype: {images_data.dtype}"
            )

            for i, img_data in enumerate(images_data):
                try:
                    # Check if data is compressed/encoded (1D array indicates compressed JPEG/PNG)
                    if len(img_data.shape) == 1 or (
                        len(img_data.shape) == 2 and img_data.shape[0] == 1
                    ):
                        # Compressed image data, decode it
                        if len(img_data.shape) == 2:
                            img_data = img_data.flatten()

                        # Try to decode as JPEG/PNG using PIL
                        img = Image.open(io.BytesIO(img_data.tobytes()))
                        output_path = os.path.join(
                            args.output_dir, f"{i}_{camera_name}.jpg"
                        )
                        img.save(output_path, "JPEG", quality=95)
                    else:
                        # Raw pixel data
                        img_array = img_data.copy()

                        # Convert to proper dtype
                        if img_array.dtype != np.uint8:
                            if img_array.max() <= 1.0:
                                img_array = (img_array * 255).astype(np.uint8)
                            else:
                                img_array = img_array.astype(np.uint8)

                        # Handle different channel orders
                        if len(img_array.shape) == 3:
                            if img_array.shape[0] == 3 or img_array.shape[0] == 1:
                                img_array = np.transpose(img_array, (1, 2, 0))

                            if img_array.shape[2] == 3:
                                img_array = img_array[:, :, ::-1]

                        img = Image.fromarray(img_array)
                        output_path = os.path.join(
                            args.output_dir, f"{i}_{camera_name}.jpg"
                        )
                        img.save(output_path, "JPEG", quality=95)

                    images_saved += 1
                except Exception as e:
                    print(f"Error processing frame {i} of {camera_name}: {e}")
                    print(f"Data shape: {img_data.shape}, dtype: {img_data.dtype}")

            print(f"Extracted {len(images_data)} frames from {camera_name}")

    end_time = time.time()
    elapsed = end_time - start_time

    print("\nProcessing complete!")
    print(f"Processed {args.num_frames} frames in {elapsed:.3f} seconds")
    print(f"State shape: {state_all.shape}, Action shape: {action_all.shape}")
    print(f"Images saved: {images_saved}")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
