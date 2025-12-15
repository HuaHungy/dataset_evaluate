import os
import subprocess


def extract_specific_frame(video_path, frame_index, output_path="output.jpg"):
    """
    使用系统 FFmpeg 提取指定帧，专门解决 AV1/H.265 解码报错问题
    """
    # 构造命令：
    # -vf select=eq(n\,FRAME) : 视频过滤器，只选择序号为 n 的帧
    # -frames:v 1 : 只输出 1 帧后停止
    cmd = [
        "ffmpeg",
        "-i",
        video_path,
        "-vf",
        f"select=eq(n\\,{frame_index})",
        "-vsync",
        "vfr",
        "-frames:v",
        "1",
        "-q:v",
        "2",  # 图片质量 (2-31, 2最好)
        "-y",  # 覆盖已存在文件
        output_path,
    ]

    # print(f"🔨 正在尝试提取第 {frame_index} 帧...")
    try:
        # 执行命令，捕获错误输出以便调试
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )

        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            # print(f"✅ 成功: 已保存至 {output_path}")
            pass
        else:
            print("❌ 提取失败。FFmpeg 输出日志如下：")
            print(result.stderr)  # 打印错误日志帮助排查

    except FileNotFoundError:
        print("❌ 错误: 未找到 ffmpeg。请确保已安装 ffmpeg 并添加到环境变量。")


if __name__ == "__main__":
    # 你的 AV1 视频路径
    extract_frame_ffmpeg_cmd("input.mp4", 0)
