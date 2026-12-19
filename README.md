# Robotdoglite3

Lite3 四足机器狗的视觉巡检与短程避障项目。组员可以先在 Windows 模拟器练习场景布置、表盘识别和绕障，再把同一套检测与规划代码部署到 ROS 2 Foxy 感知主机。

![模拟器内的短程绕障与任务地图](Lite3_离线模拟器/到点实验.png)

**现场进度（2026-12-19）**　已在 Lite3 上查看 D435i 深度图和障碍标红，静止采集时可匹配 IMU 与里程计。部分画面仍有深度缺失。自主绕障暂停，尚未通过实机绕行验收。上图来自模拟器。

[现场工具与模型准备](docs/现场工具.md)收录彩色手势、读表、测距、深度预览和视频导出的入口。

当前 401 帧合成对照中有 2 帧漏判、7 帧误拦。两种漏判场景分别是相机后移 2 cm 后仍用原标定、透明物体只返回背景深度。实际部署时需重新测量安装位置，并避开玻璃、台阶等无法可靠观测的环境。

## 先在电脑上运行

下载完整仓库并解压，保留中文目录结构。在项目根目录打开 PowerShell。推荐 Windows x64、64 位 Python 3.12，安装 Python 时勾选 Tcl/Tk。

```powershell
python -m pip install -r requirements.txt
python -B ".\Lite3_离线模拟器\src\sim_app.py"
```

安装依赖后也可以双击 [启动模拟器.cmd](Lite3_离线模拟器/启动模拟器.cmd)。模拟器在电脑上运行，不会连接或控制机器狗。

### 电脑摄像头手势点动

上传新版实机程序后，Windows 端按[模型准备](docs/现场工具.md)下载模型，并安装 requirements-gesture.txt 中的依赖。先看[实机手势操作](Lite3_离线模拟器/实机手势操作.txt)，运行[实机手势控制](Lite3_离线模拟器/实机手势控制.cmd) 选 1 只读回显。电脑本地识别，通过 Windows OpenSSH 传动作名。选 2 前需按现场操作卡做好标定、感知与急停检查，并在现场确认唯一的底盘节点。竖拇指仅做准备。已做离线测试，尚未验证真机响应。

### 模拟器手势与指令终端

下方终端支持中英文指令。[全部命令表](Lite3_离线模拟器/全部命令表.html)列出模拟和实机的区别。

常用现场写法可在模拟器逐条演练。先输入 `bash lab.sh camera` 和 `bash lab.sh check`，再输入 `bash lab.sh go --walk`。按模拟提示确认，直接回车可取消。模拟终端不会访问 SSH、ROS 或底盘。

输入 `gauges` 载入六表，再输入 `scan` 读表。原物体和传感器面板在「场景编辑」中。[手势指令表](Lite3_离线模拟器/手势指令表.txt)

要用电脑摄像头，按[模型准备](docs/现场工具.md)放置模型，在同一 Python 环境额外安装 `python -m pip install -r requirements-gesture.txt`，再点击「开启摄像头」。竖起拇指开始任务，张掌暂停，拇指向下读表。摄像头默认关闭，识别在本机完成。运行 `python -B Lite3_离线模拟器/src/check_terminal.py` 可在不调用摄像头和音响的情况下测试指令。

手势模块使用 [MediaPipe Gesture Recognizer](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer) 和需另行下载的 [Google 手势模型](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task)。食指朝向由本项目根据手部关键点判断。

| 要做的事 | 怎么操作 |
| --- | --- |
| 绕过凳子 | 选「实验室」和「单障绕行」，在终端依次输入 `mode go`、`start`。右侧切到「任务地图」看轨迹。 |
| 识别六块表 | 载入「六表巡检」，将右侧画面切到「表盘识别」。选中单张表可以调整距离和角度。终端显示检测结果。 |
| 手动驾驶 | 点模拟画面空白处，W/S 前后、A/D 横移、Q/E 或右键横拖转向。按 `/` 回到终端，输入框内打字不会驾驶。 |
| 终端短动作 | 输入 `forward`、`left` 或 `right`。鼠标中键环绕，滚轮缩放，Esc 暂停。 |
| 检查相机误判 | 双击 [验证深度相机.cmd](Lite3_离线模拟器/验证深度相机.cmd) 生成合成实验报告，或将实机 .l3cap 文件、四段采集目录拖到脚本上分析。 |

也可以单独识别图片。编号按检出结果逐行从左到右排列。

```powershell
python -B ".\实机避障\程序\gauge_reader.py" --image ".\赛事资料\2026表盘\表盘3.jpg"
```

## 代码在哪里

| 目录 | 内容 |
| --- | --- |
| [实机避障/程序](实机避障/程序) | 相机采集、深度滤波、地面估计、三维通道判断、表盘与赛场目标识别、短程绕障、ROS 2 节点 |
| [Lite3_离线模拟器/src](Lite3_离线模拟器/src) | 场景、相机渲染、动作、传感器干扰、交互界面、回放与测试 |
| [赛事资料](赛事资料/来源.txt) | 运行所需的两套表盘和赛场地面图及其来源 |
| [实机避障/彩色手势](实机避障/彩色手势) | 狗头相机手势识别、预览与打包 |
| [实机避障/测试](实机避障/测试) | 独立的手势、深度显示和离线路线测试 |
| [arm](arm) | 五轴机械臂串口控制脚本，在感知主机上运行，见[机械臂控制说明](arm/README.md) |
| [docs](docs/README.md) | 文档索引 |

虚拟相机生成 RGB 图与毫米深度。模拟器直接导入实机目录中的算法。三维通道判断以机身最前缘为前向距离参考，默认关注前方 1 m、离地至少 10 cm 的点。这个阈值用于触发停车请求，实际停稳距离还受速度、时延和制动影响。

模拟器包含 Windows x64 渲染库和 [C 源码](Lite3_离线模拟器/src/lab_render.c)。如需重新编译，关闭模拟器，在 x64 Native Tools Command Prompt 中进入 `Lite3_离线模拟器\src`，运行 `cl /O2 /LD /MD lab_render.c /link /OUT:lab_render.dll`。

## 连接实机与采集

Windows 传输脚本使用 OpenSSH 主机别名 `lite3`。在本机 `%USERPROFILE%\.ssh\config` 中填写感知主机的实际地址和用户名。需要跳板时，在 `Host lite3` 下加 `ProxyJump` 并在本机配置对应跳板。请勿将登录凭据或实测标定提交到仓库。

```text
Host lite3
    HostName <感知主机地址>
    User <登录用户名>
```

先用 `ssh lite3` 确认目标主机，再双击 [上传实验包.cmd](实机避障/程序/上传实验包.cmd)。也可用 SFTP 把该目录内的 .py、.sh 和 depth_kernels.c 文件传至感知主机的 `~/lite3_lab/`。两种方式都保留已有标定和记录。

保持机器狗静止、禁用运动。第一个 SSH 窗口启动相机后保持运行。

```bash
bash ~/lite3_lab/lab.sh camera
```

第二个 SSH 窗口逐条执行。先确认深度写入和彩色照片数量都在增加，再进行表盘识别。

```bash
bash ~/lite3_lab/lab.sh record --seconds 12 --fps 5 --color
bash ~/lite3_lab/lab.sh gauge --once
```

深度与匹配内参保存在 `~/lite3_lab/runs/` 的 .l3cap 文件，彩色照片独立保存，每秒最多一张，未逐像素配准。结束后用 [取回实验记录.cmd](实机避障/程序/取回实验记录.cmd) 复制回 Windows。

程序不负责起立。相机进程退出、数据中断或检测结果为 UNKNOWN 时停止试走。进行运动实验前，按[现场操作卡](实机避障/现场操作卡.md)完成标定、只读预检和人工接管验证，并由现场队友负责急停。

## 离线测试

在仓库根目录运行。下列命令只使用本地数据，无需 ROS 或真机。随实机程序上传的检查保留在 [程序](实机避障/程序) 中，独立测试集中在 [测试](实机避障/测试) 中。

```powershell
python -B ".\实机避障\程序\check_corridor.py"
python -B ".\实机避障\程序\check_lab.py"
python -B ".\实机避障\程序\check_capture.py"
python -B ".\实机避障\程序\check_hand.py"
python -B ".\实机避障\程序\check_rgb_hand.py"
python -B ".\实机避障\测试\check_hand_ros.py"
python -B ".\Lite3_离线模拟器\src\check_gesture_link.py"
python -B ".\Lite3_离线模拟器\src\sim_checks.py"
python -B ".\Lite3_离线模拟器\src\check_camera_trials.py"
```

更详细的操作见[模拟器使用说明](Lite3_离线模拟器/使用说明.txt)。
