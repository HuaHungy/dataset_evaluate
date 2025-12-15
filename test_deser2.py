from rosbags.highlevel import AnyReader
from pathlib import Path

bag_file = "转化前数据/R1_Lite_stack_baskets/RB250527007_20250715181445224_RAW.bag"

with AnyReader([Path(bag_file)]) as reader:
    typestore = reader.typestore
    
    count = 0
    for connection, timestamp, rawdata in reader.messages():
        if 'feedback_arm_left' in connection.topic:
            # Deserialize using typename string
            msg = typestore.deserialize_ros1(rawdata, connection.msgtype)
            
            print(f"Message type: {type(msg)}")
            print(f"Fields: {[x for x in dir(msg) if not x.startswith('_')][:15]}")
            if hasattr(msg, 'position'):
                print(f"Position length: {len(msg.position)}")
                print(f"Position: {msg.position}")
            
            count += 1
            if count >= 1:
                break
