import argparse
import os
import shutil


def copy_specific_images(dir_path, n):
    """
    Copy specific images from camera/0 to camera/n-1 to output/agilex.

    Args:
        dir_path (str): Path to the directory with the same structure as 29471
        n (int): Number of frames to process (0 to n-1)
    """
    # Check if dir_path exists
    if not os.path.isdir(dir_path):
        print(f"Directory {dir_path} does not exist")
        return

    files = ["head_color.jpg", "hand_left_color.jpg", "hand_right_color.jpg"]

    # Target dir
    target_dir = "output/agilex"
    os.makedirs(target_dir, exist_ok=True)

    for i in range(n):
        # Source files
        source_dir = os.path.join(dir_path, "camera", str(i))
        if not os.path.isdir(source_dir):
            print(f"Source directory {source_dir} does not exist, skipping")
            continue

        for file in files:
            src = os.path.join(source_dir, file)
            if os.path.isfile(src):
                dst = os.path.join(target_dir, f"{i}_{file}")
                shutil.copy(src, dst)
            #     print(f"Copied {src} to {dst}")
            # else:
            #     print(f"File {src} not found")


def main():
    parser = argparse.ArgumentParser(
        description="Copy specific images from camera/0 to camera/n-1 to output/agilex"
    )
    parser.add_argument(
        "dir_path", help="Path to the directory with the same structure as 29471"
    )
    parser.add_argument(
        "--n", type=int, default=1, help="Number of frames to process (0 to n-1)"
    )
    args = parser.parse_args()

    copy_specific_images(args.dir_path, args.n)


if __name__ == "__main__":
    main()
