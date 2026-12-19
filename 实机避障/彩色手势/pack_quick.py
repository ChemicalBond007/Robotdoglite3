"""Build a small local RGB-only runner from the tested Lite3 control components."""
import ast,base64,hashlib,io,textwrap,zipfile
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent/'程序'
def select(file,names):
    text=(src/file).read_text(encoding='utf8')
    tree=ast.parse(text)
    kept=[]
    for node in tree.body:
        key=getattr(node,'name',None)
        if isinstance(node,ast.Assign):
            key=getattr(node.targets[0],'id',None)
        if key in names:
            kept.append(ast.get_source_segment(text,node))
    assert len(kept)==len(names),names
    return '\n\n'.join(kept)+'\n'
modules={
    '__main__.py':(here/'quick.py').read_text(encoding='utf8'),
    'hand_motion.py':'import math\n'+select('hand_motion.py',('SIGNS','DIRECTIONS','ZERO','TIMEOUT','HOLD','MAX_ACTION','GestureGate')),
    'rgb_hand.py':('import hashlib,math,runpy,sys\nfrom pathlib import Path\nimport numpy as np\n'
                   +select('rgb_hand.py',('DIGEST','NAMES','interpret_pose','load_detector'))),
    'one_move.py':(here/'one_move.py').read_text(encoding='utf8'),
    'motion_time.py':(src/'motion_time.py').read_text(encoding='utf8'),
    'rgb_posture.py':(src/'rgb_posture.py').read_text(encoding='utf8').replace('from horizon_distance import stamp_ns',select('horizon_distance.py',('stamp_ns',))),
    'color_only.py':(here/'color_only.py').read_text(encoding='utf8'),
    'live_view.py':(here/'live_view.py').read_text(encoding='utf8')
}
payload=io.BytesIO()
with zipfile.ZipFile(payload,'w') as z:
    for name,body in modules.items():
        ast.parse(body,feature_version=(3,8))
        z.writestr(zipfile.ZipInfo(name),body,compress_type=zipfile.ZIP_DEFLATED)
raw=payload.getvalue()
digest=hashlib.sha256(raw).hexdigest()
script="""python3 -I - <<'LITE3_COLOR_ONLY'
from pathlib import Path
import base64,hashlib,os,socket
if socket.gethostname().split('.')[0]!='lite' or not Path('/opt/ros/foxy/setup.bash').is_file():
    raise SystemExit('请在 Lite3 感知主机运行')
model=Path.home()/'lite3_rgb_873927c7.pyz'
if not model.is_file() or hashlib.sha256(model.read_bytes()).hexdigest()!='873927c7380a012c3e02804fffc4b3365ef0294e67c4a559a35efc0c74a7d71d':
    raise SystemExit('未找到之前使用的狗端彩色模型')
data=base64.b64decode(b'''
PAYLOAD
''')
if hashlib.sha256(data).hexdigest()!='DIGEST':
    raise SystemExit('粘贴不完整')
target=Path.home()/'lite3_color_SHORT.pyz'
if not target.exists():
    with target.open('xb') as f:
        f.write(data)
if target.is_symlink() or target.read_bytes()!=data:
    raise SystemExit('同名文件内容不符')
launcher=b'''#!/usr/bin/env bash
set -e
source /opt/ros/foxy/setup.bash
if [[ -r "$HOME/lite_cog_ros2/transfer/install/setup.bash" ]]; then
  source "$HOME/lite_cog_ros2/transfer/install/setup.bash"
fi
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python3 -B -u "$HOME/lite3_color_SHORT.pyz"
'''
sh=target.with_suffix('.sh')
if not sh.exists():
    with sh.open('xb') as f:
        f.write(launcher)
if sh.is_symlink() or sh.read_bytes()!=launcher:
    raise SystemExit('同名启动文件不符')
print('以后重开用 bash ~/lite3_color_SHORT.sh',flush=True)
with open('/dev/tty','rb') as tty:
    os.dup2(tty.fileno(),0)
os.execlp('bash','bash',str(sh))
LITE3_COLOR_ONLY
"""
script=script.replace('DIGEST',digest).replace('SHORT',digest[:8]).replace('PAYLOAD','\n'.join(textwrap.wrap(base64.b64encode(raw).decode(),128)))
out=here.parents[1]/'纯彩色手势_窗口3粘贴.txt'
out.write_bytes(script.encode('utf8'))
print('lite3_color_'+digest[:8],len(script))
