# Lite3 五轴协作机械臂控制说明

本目录包含运行在 Lite3 感知主机（`/dev/ttyUSB0`，115200 bps）上的机械臂控制脚本，基于厂商 JSON 串口协议（`T=105` 状态查询、`T=122` 度制关节控制、`T=210` 扭矩锁控制）。

## 脚本一览

| 文件 | 用途 |
| --- | --- |
| `arm_shutdown_pose.py` | 一键将机械臂缓慢折叠到关机前姿态 |
| `armctl.py` | 命令行单次控制（查询状态、单关节相对移动、绝对定位、夹爪开合） |
| `arm_teleop.py` | 终端单键交互遥控，带软件急停和复位确认 |

## 环境与串口权限

- 依赖：`python3`、`pyserial`
- 默认串口：`/dev/ttyUSB0`，波特率 `115200`
- 若运行提示 `PermissionError: [Errno 13] Permission denied: '/dev/ttyUSB0'`，在感知主机执行：

```bash
sudo usermod -aG dialout ysc && sudo chmod 666 /dev/ttyUSB0
```

## 关节定义与软件限位

| 关节 | 名称 | 限位 (°) | 方向说明 |
| --- | --- | --- | --- |
| `b` | 底盘旋转 | `-180 ~ 180` | 水平旋转，正值顺时针，默认 `0°` |
| `s` | 肩关节 | `-90 ~ 90` | 垂直地面为 `0°`，正值向前，负值向后仰 |
| `e` | 肘关节 | `-90 ~ 90` | 水平为 `0°`，正值向下/向内折拢，负值向上展开 |
| `w` | 手腕旋转 | `-90 ~ 90` | 电机线朝下为 `0°` |
| `h` | 末端夹爪 | `-45 ~ 45` | `-45°` 最大张开，`45°` 闭合（`T=105` 不回报 `h`，脚本将上次值保存在 `~/.armctl_last_h`） |

## 关机前折叠：`arm_shutdown_pose.py`

将机械臂以默认 `5°/s` 的低速缓慢折叠到关机前姿态（`b=0, s=-85, e=85, w=0, h=45`），动作前后自动读取并打印 `T=1051` 关节角度与末端 `XYZ` 坐标。

```bash
# 常规折叠（默认速度 5°/s，加速度 10°/s²）
python3 arm_shutdown_pose.py

# 折叠到位后额外下发 T=210 cmd=0 释放扭矩锁
python3 arm_shutdown_pose.py --torque-off

# 指定运动速度（范围 1~30 °/s）
python3 arm_shutdown_pose.py --speed 8

# 仅读取当前状态并打印待发指令，不驱动机械臂
python3 arm_shutdown_pose.py --dry-run
```

> 说明：实机在 `s=-85°` 折叠到位后，`T=1051` 回读的肩关节角度可能显示在 `90°` 附近（如 `91°~93°`），属于固件编码器回读跳变现象；实际位置请结合现场目视与末端 `XYZ` 确认。

## 命令行单次控制：`armctl.py`

每次发送全部 5 个关节目标，避免未指定的关节被固件复位。

```bash
python3 armctl.py status                        # 查询当前角度与末端 XYZ
python3 armctl.py goto b=0 s=0 e=0 w=0 h=0      # 归位到默认 0° 姿态
python3 armctl.py move s -10                    # 相对当前位置移动肩关节 -10°
python3 armctl.py grip open                     # 张开夹爪（h=-45°）
python3 armctl.py grip close                    # 闭合夹爪（h=45°）
python3 armctl.py h 0                           # 单独设置/同步夹爪角度
```

## 交互遥控：`arm_teleop.py`

```bash
python3 arm_teleop.py            # 进入单键交互控制
python3 arm_teleop.py --status   # 仅打印当前状态并退出
```

常用按键（主键盘，无需回车）：
- `1`/`2` 底盘 `b -/+`、`3`/`4` 肩 `s -/+`、`5`/`6` 肘 `e -/+`、`7`/`8` 腕 `w -/+`
- `o`/`c` 夹爪张开/闭合
- `0` 后 3 秒内按 `y`：以 `10°/s` 复位至 `b=0 s=0 e=0 w=0 h=0`
- `x` 或空格：读取实际角度并就地锁定停止；`q` 或 `Ctrl+C`：先停止再退出

## 安全注意事项

1. 运行任何移动或折叠脚本前，确认机械臂周围无人员与障碍物，且线缆无缠绕或拉扯。
2. 软件停止指令和 `Ctrl+C` **不是硬件急停**；如发生异常动作或碰撞风险，请立即断开机械臂 **12V 电源**。
3. 折叠到位后请先目视确认机械臂稳定，再切断 12V 供电。
