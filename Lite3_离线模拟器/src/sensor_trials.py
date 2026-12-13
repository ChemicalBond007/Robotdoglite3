"""Reproducible sensor faults. Only the virtual sensor can see these controls."""
import numpy as np


FAULTS = {
    "无附加干扰": "单独测试一种故障，或叠加上方选项。切回无干扰后，已锁停的实验需回到起点。",
    "深度窄缺口": "在通道中造成一条缺测带，模拟双目遮挡或无纹理。可见光阴影不等于深度缺失。",
    "孤立近点": "在远背景上注入单个约 0.8 米的错误深度。看到孤点先停车复核，不据此选绕行方向。",
    "地面无回波": "地面局部丢失深度，模拟反光、吸光或遮挡。保持未知，不把黑洞补成平地。",
    "地面异常低": "局部深度延长，模拟低于拟合平面的回波。只验证异常保护，不能据此判断台阶可通行。",
    "深度饱和": "小块像素变成 65535，按缺测处理，不能当成 65 米外的背景。",
    "散落缺测": "随机移除约 3% 的测量。用于比较零星缺点与连片盲区。",
    "安装偏航 +3°": "虚拟相机向右偏 3°，检测仍使用名义安装值。观察绕行和侧边界的敏感性。",
    "相机后移 2 cm": "虚拟相机向后偏 2 厘米，故意不改检测配置。用来复现一米附近的距离偏差。",
}


def corrupt(raw, fault, frame=0):
    """Inject an exposure fault in place, scaled with the image dimensions."""
    h, w = raw.shape
    if fault == "深度窄缺口":
        d = max(1, round(w / 192))
        raw[round(.50*h):round(.76*h), w//2-d:w//2+d] = 0
    elif fault == "孤立近点":
        # Never turn a closer real measurement or a missing pixel into a far one.
        v, u = round(.54*h), w//2
        if raw[v,u] > 1100:
            raw[v,u] = 799
    elif fault in ("地面无回波", "地面异常低"):
        patch = raw[round(.85*h):round(.93*h), round(.43*w):round(.57*w)]
        if fault == "地面无回波":
            patch[:] = 0
        else:
            patch[:] = np.minimum(np.rint(patch.astype(float)*1.35),65535).astype(np.uint16)
    elif fault == "深度饱和":
        raw[round(.53*h):round(.64*h), round(.47*w):round(.53*w)] = 65535
    elif fault == "散落缺测":
        raw[np.random.default_rng(7201+frame).random(raw.shape) < .03] = 0
    elif fault not in FAULTS:
        raise ValueError("未知的相机干扰设置")
    return raw
