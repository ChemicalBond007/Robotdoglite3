"""Local webcam input for the simulator. No camera is opened at import time."""
from dataclasses import dataclass
from pathlib import Path
import math
import sys
import threading
import time

from PIL import Image, ImageDraw, ImageOps


# code, hand sign, action. Used for both help and event feedback.
SIGNS = (
    ("start", "竖拇指", "开始 / 继续"),
    ("stop", "五指张开", "立即暂停"),
    ("scan", "拇指向下", "读表播报"),
    ("forward", "食指向上", "前进 20 cm"),
    ("left", "食指向左", "左转 30°"),
    ("right", "食指向右", "右转 30°"),
    ("cancel", "握拳", "取消任务"),
)
NAMES = {code: sign for code, sign, _ in SIGNS}
HOLD = .5
CHAINS = ((0,1,2,3,4), (0,5,6,7,8), (5,9,10,11,12), (9,13,14,15,16),
          (13,17,18,19,20), (0,17))
ROOT = Path(__file__).resolve().parent


class HoldGate:
    """Require consecutive fresh samples. Latch until a clear release or a new sign."""
    def __init__(self):
        self.current = self.latched = None
        self.last = self.since = self.progress = 0.

    def sample(self, command, now):
        if command != self.current or now - self.last > .32:
            self.since = now
        self.current, self.last = command, now
        self.progress = 0.
        if not command:
            if now - self.since >= .25:
                self.latched = None
            return
        if command == self.latched:
            self.progress = 1.
            return
        self.progress = 1. if command == "stop" else min(1., (now - self.since) / HOLD)
        if self.progress >= 1.:
            self.latched = command
            return command


def hand_command(label, score, points):
    """Coordinates in pixels of the mirrored preview, not normalized x/y."""
    wrist = points[0]
    palm = max(1., math.dist(wrist, points[9]))
    def raised(tip):
        return (math.dist(wrist, points[tip]) > math.dist(wrist, points[tip-2]) + .12*palm
                and math.dist(points[tip-3], points[tip]) > .42*palm)
    fingers = tuple(raised(i) for i in (8,12,16,20))
    if (label == "Open_Palm" and score >= .48) or all(fingers):
        return "stop"
    # In a mirrored preview down is still +y, for either hand. Check the
    # thumb direction even when the classifier is confident. If its label
    # flickers, only accept a visibly extended thumb below a closed hand.
    dx,dy = (points[4][i]-points[2][i] for i in (0,1))
    if dy > max(.24*palm, .85*abs(dx)) and points[4][1] > points[3][1]:
        if label=="Thumb_Down" and score>=.50:
            return "scan"
        if (label in ("","None","Thumb_Down","Closed_Fist") and not any(fingers)
                and dy>.56*palm and points[4][1]>max(y for _,y in points[5:])+.18*palm):
            return "scan"
    if label in ("Thumb_Down","Victory"):
        return None
    if label == "Thumb_Up" and score >= .6 and points[4][1] < points[3][1]:
        return "start"
    if fingers == (True, False, False, False):
        dx, dy = (points[8][i] - points[5][i] for i in (0,1))
        if abs(dx) > 1.45 * abs(dy):
            return "left" if dx < 0 else "right"
        if -dy > 1.45 * abs(dx):
            return "forward"
        return None
    if label == "Closed_Fist" and score >= .54 and not any(fingers):
        return "cancel"


@dataclass
class Sample:
    time: float
    preview: Image.Image
    command: str | None
    count: int


def interpret(result, rgb, stamp):
    """Draw on a small local preview only. Two hands cannot issue competing motions."""
    h, w = rgb.shape[:2]
    picture = ImageOps.contain(Image.fromarray(rgb), (320, 240))
    draw = ImageDraw.Draw(picture)
    commands = []
    for i, hand in enumerate(result.hand_landmarks):
        labels = result.gestures[i] if i < len(result.gestures) else []
        label, score = (labels[0].category_name, labels[0].score) if labels else ("",0.)
        points = [(p.x*w, p.y*h) for p in hand]
        commands.append(hand_command(label, score, points))
        dots = [(p.x*picture.width, p.y*picture.height) for p in hand]
        for chain in CHAINS:
            draw.line([dots[j] for j in chain], fill="#44ffce", width=2)
        for j, (x,y) in enumerate(dots):
            draw.ellipse((x-2,y-2,x+2,y+2), fill="#ffcc61" if j==8 else "white")
    cmd = "stop" if "stop" in commands else commands[0] if len(commands)==1 else None
    return Sample(stamp, picture, cmd, len(commands))


def libraries():
    folder = ROOT.parent / "gesture_lib"
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    import cv2
    import mediapipe as mp
    return cv2, mp


def recognizer(mp):
    vision = mp.tasks.vision
    options = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=(ROOT/"gesture_recognizer.task").read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)
    return vision.GestureRecognizer.create_from_options(options)


def recognize(mp, model, rgb, stamp):
    photo = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return interpret(model.recognize_for_video(photo, int(stamp*1000)), rgb, stamp)


class Webcam:
    """A single producer with a one-frame mailbox. Never enqueue old driving commands."""
    def __init__(self, index):
        self.index = index
        self.quit = threading.Event()
        self.lock = threading.Lock()
        self.latest = self.error = None
        self.started = time.monotonic()
        self.worker = threading.Thread(target=self.run, name="gesture-camera", daemon=True)
        self.worker.start()

    def read(self):
        with self.lock:
            frame, self.latest = self.latest, None
            return frame

    def close(self):
        self.quit.set()

    def run(self):
        cap = None
        stage = "模型或依赖无法加载，请解压完整便携包"
        try:
            cv, mp = libraries()
            with recognizer(mp) as model:
                stage = "无法打开摄像头，请检查权限、占用或换编号"
                if self.quit.is_set():
                    return
                cap = cv.VideoCapture(self.index, cv.CAP_DSHOW)
                if not cap.isOpened() and not self.quit.is_set():
                    cap.release()
                    cap = cv.VideoCapture(self.index)
                if not cap.isOpened():
                    self.error = stage
                    return
                cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
                while not self.quit.is_set():
                    stage = "摄像头已断开，请检查设备并重新开启"
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        self.error = stage
                        return
                    stamp = time.monotonic()
                    stage = "无法识别当前画面，请重新开启手势"
                    rgb = cv.cvtColor(cv.flip(bgr, 1), cv.COLOR_BGR2RGB)
                    frame = recognize(mp, model, rgb, stamp)
                    with self.lock:
                        # A brief open palm must survive a slow UI repaint.
                        if not self.latest or self.latest.command != "stop":
                            self.latest = frame
                    self.quit.wait(max(.001, .055 - (time.monotonic()-stamp)))
        except Exception as exc:
            self.error = f"{stage} ({type(exc).__name__})"
            print(f"[gesture] {exc}", file=sys.stderr)
        finally:
            if cap is not None:
                cap.release()
