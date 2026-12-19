import time
import numpy as np
import pyrealsense2 as rs

pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
opened = False
frames = samples = 0
last_id = None
stage = "打开 D435i 深度流"
try:
    print("只开深度，目标 640x480 Z16 30 fps，约 12 秒后自动退出", flush=True)
    profile = pipe.start(cfg)
    opened = True
    stage = "读取深度单位"
    unit = profile.get_device().first_depth_sensor().get_depth_scale()
    if not 0 < unit < 1:
        raise RuntimeError("深度单位无效")
    stage = "等待新深度帧"
    start = due = time.monotonic()
    while time.monotonic() - start < 12:
        d = pipe.wait_for_frames(5000).get_depth_frame()
        if not d or d.get_frame_number() == last_id:
            continue
        last_id = d.get_frame_number()
        frames += 1
        now = time.monotonic()
        if now < due:
            continue
        due = now + 0.5
        raw = np.asanyarray(d.get_data())
        h, w = raw.shape
        patch = raw[h//2-20:h//2+20, w//2-20:w//2+20]
        good = patch[(patch > 0) & (patch < 65535)]
        if good.size >= patch.size / 2:
            text = "%.3f m" % (float(np.median(good)) * unit)
            samples += 1
        else:
            text = "中心有效像素不足"
        print("%4.1fs  帧号 %s  中心有效 %.0f%%  %s" %
              (now-start, last_id, 100*good.size/patch.size, text), flush=True)
    print("新深度帧", frames, "有效测距次数", samples, "平均 %.1f 帧/秒" % (frames / (time.monotonic()-start)))
except RuntimeError as exc:
    print("失败阶段", stage, "已收帧", frames, "原因", exc, flush=True)
except KeyboardInterrupt:
    print("已取消")
finally:
    if opened:
        pipe.stop()
