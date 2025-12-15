#!/usr/bin/env python3
"""Test rosbags API to find correct usage"""

from pathlib import Path

from rosbags.highlevel import AnyReader

bag_file = "转化前数据/R1_Lite_stack_baskets/RB250527007_20250715181445224_RAW.bag"

with AnyReader([Path(bag_file)]) as reader:
    # Check connections
    for conn in reader.connections:
        if "feedback_arm_left" in conn.topic:
            print(f"Connection: {conn.topic}")
            print(f"  msgtype: {conn.msgtype}")
            break

    # Read a few messages
    count = 0
    for connection, timestamp, rawdata in reader.messages():
        if "feedback_arm_left" in connection.topic:
            print(f"\nMessage from: {connection.topic}")
            print(f"  Type of rawdata: {type(rawdata)}")
            print(f"  Length: {len(rawdata)}")

            # Try to check if it's already deserialized
            print(f"  Has attributes: {hasattr(rawdata, 'p_des')}")
            print(
                f"  Dir sample: {[x for x in dir(rawdata) if not x.startswith('_')][:5]}"
            )

            count += 1
            if count >= 2:
                break
