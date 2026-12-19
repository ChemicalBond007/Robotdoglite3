"""Build the exact RGB model bundle expected by rgb_hand.py and pack_quick.py."""
import ast
import hashlib
import io
from pathlib import Path
import zipfile

here = Path(__file__).resolve().parent
src = here.parents[1]/'Lite3_离线模拟器'/'src'
original = (src/'gesture_input.py').read_text(encoding='utf-8')
parts = ['import math, pkgutil']
for node in ast.parse(original).body:
    if (isinstance(node,ast.Assign) and getattr(node.targets[0],'id','')=='CHAINS'
            or isinstance(node,ast.FunctionDef) and node.name=='hand_command'):
        parts.append(ast.get_source_segment(original,node))
assert len(parts)==3
parts.append((here/'landmarks.py').read_text(encoding='utf-8'))
parts.append((here/'preview.py').read_text(encoding='utf-8'))
program = '\n\n'.join(parts)
ast.parse(program,feature_version=(3,8))

# Reproduce the original deployment archive on any checkout. Preserve its ZIP
# timestamps, entry flags and order so the robot can verify the pinned SHA-256.
MODELS = {
    'palm_detection_mediapipe_2023feb.onnx': '78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c',
    'handpose_estimation_mediapipe_2023feb.onnx': 'db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c',
}
EXPECTED = '873927c7380a012c3e02804fffc4b3365ef0294e67c4a559a35efc0c74a7d71d'
for name, expected in MODELS.items():
    path = here / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f'模型缺失或摘要不符，请查阅 docs/现场工具.md 并检查 {name}')


def add(archive, name, data, second=None):
    clock = (17, 14, 0) if second is None else (17, 9, second)
    info = zipfile.ZipInfo(name, (2026, 12, 19, *clock))
    info.create_system = 0
    info.external_attr = 0o600 << 16 if second is None else 0o100666 << 16
    archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


buf = io.BytesIO()
with zipfile.ZipFile(buf, 'w') as archive:
    add(archive, '__main__.py', program)
    add(archive, 'assets/__init__.py', '')
    for name, sec in (
        ('palm_detection_mediapipe_2023feb.onnx', 54),
        ('palm_detection_mediapipe.LICENSE', 54),
        ('handpose_estimation_mediapipe_2023feb.onnx', 56),
        ('handpose_estimation_mediapipe.LICENSE', 58),
    ):
        add(archive, 'assets/' + name, (here / name).read_bytes(), sec)
    add(archive, 'assets/SOURCES.txt',
        'Unmodified OpenCV Zoo models and licenses from https://github.com/opencv/opencv_zoo/tree/main/models/\n')
digest = hashlib.sha256(buf.getvalue()).hexdigest()
if digest != EXPECTED:
    raise SystemExit('打包结果与部署版不符，请核对源码、许可证和 zlib 版本。SHA-256 ' + digest)
out = here / 'lite3_rgb.pyz'
out.write_bytes(buf.getvalue())
print(out, digest)
