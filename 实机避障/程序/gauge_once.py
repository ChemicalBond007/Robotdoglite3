from pathlib import Path
import sys
if not Path('gauge_reader.py').is_file():
    sys.exit('请先 cd 到本次上传成功行显示的目录，确认有 gauge_reader.py。')
try:
    import pyrealsense2 as rs
    import numpy as np
    from gauge_reader import read_gauges, report
except ImportError as exc:
    sys.exit('此主机无法直接读彩色相机，缺少依赖或加载失败：' + str(exc))
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
started = False
try:
    pipeline.start(config)
    started = True
    for i in range(10):
        frame = pipeline.wait_for_frames(5000).get_color_frame()
        if not frame:
            sys.exit('这次没有彩色帧。')
    rgb = np.asanyarray(frame.get_data()).copy()
except RuntimeError as exc:
    sys.exit('彩色取图失败：' + str(exc))
finally:
    if started:
        pipeline.stop()
print('收到彩色图', rgb.shape)
print(report(read_gauges(rgb)))
