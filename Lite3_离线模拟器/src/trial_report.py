"""Local reports for the Lite3 depth checks. No data leaves the computer."""
import base64
from collections import Counter, defaultdict
from html import escape
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from sim_views import font


ACTION={"BLOCK":"检出", "CLEAR":"畅通", "CHECK":"复核", "NONE":"未判定"}
TRUTH={"BLOCK":"有障碍", "CLEAR":"应畅通", "CHECK":"应复核", "NONE":"未标注"}
INK={"CLEAR":"#007c60", "CHECK":"#985500", "BLOCK":"#b63346", "NONE":"#486170"}


def summary(rows,field="action"):
    labeled=[r for r in rows if r["truth"]!="NONE" and r[field] in ("BLOCK","CLEAR","CHECK")]
    need=[r for r in labeled if r["truth"]!="CLEAR"]
    allowed=[r for r in labeled if r["truth"]=="CLEAR"]
    return dict(n=len(labeled),need=len(need),allowed=len(allowed),
                miss=sum(r[field]=="CLEAR" for r in need),
                extra=sum(r[field]!="CLEAR" for r in allowed),
                review=sum(r[field]=="CHECK" for r in labeled),
                hit=sum(r[field]=="BLOCK" for r in labeled))


def list_cases(rows):
    report=defaultdict(list)
    for row in rows:
        report[row["group"]+" / "+row["case"]].append(row)
    return report


def comparison(rows):
    reference=[r for r in rows if r["prior"]]
    old=summary(reference,"prior")
    now=summary(reference)
    return old,now


def counts_text(rows):
    n=Counter(r["action"] for r in rows)
    return "  ·  ".join(f"{ACTION[k]} {n[k]}" for k in ("CLEAR","BLOCK","CHECK","NONE") if n[k])


def frame_sheet(path, rows, pictures):
    old,now=comparison(rows)
    cases=list_cases(rows)
    white="#ffffff"
    dark="#102c37"
    panel="#f1f5f5"
    img=Image.new("RGB",(1600,1128),panel)
    g=ImageDraw.Draw(img)
    def txt(x,y,s,pt=21,fill=dark,bold=False,align="lt"):
        g.text((x,y),s,font=font(pt,bold),anchor=align,fill=fill)
    g.rectangle((0,0,1600,200),fill=dark)
    txt(48,28,"LITE3     /     深度相机实验     /     离线输入",19,"#74dcc0",True)
    txt(48,73,"一米通道里，哪些情况会让机器狗停下？",42,white,True)
    txt(50,150,f"{len(cases)} 组 · {len(rows)} 帧      前向 ≤ 1 m      离地 ≥ 10 cm      通道半宽 25 cm",21,"#bfdae1")
    txt(1550,37,"需停却判畅通",21,"#bfdae1",False,"rt")
    if old["n"]==len(rows):
        txt(1550,79,f'{old["miss"]}  →  {now["miss"]}  帧',40,white,True,"rt")
        txt(1550,151,f'同帧对照  /  {now["need"]} 帧应拦截',19,"#bfdae1",False,"rt")
    else:
        metrics=summary(rows)
        txt(1550,79,f'{metrics["miss"]} / {metrics["need"]} 帧',40,white,True,"rt")
    panels=(
        ("光照 / 侧柱投影","CLEAR","移动灯光","明暗变化，深度未变"),
        ("基本几何 / 12 mm 细杆","BLOCK","12 毫米细杆","窄而连续，保留障碍"),
        ("故障注入 / 孤立近点","CHECK","远处错配为近点","孤点停车，禁止据此转向"),
        ("故障注入 / 细杆被缺口盖住","CHECK","窄缺口挡住细杆","深度缺失，无法确认通行"),
        ("故障注入 / 近地低回波","CHECK","地面下方出现回波","疑似落差，不补成平地"),
        ("步态边界 / 10 cm 高 · 99 cm 远","CHECK","点头时的低障碍","按地面校正后发现风险"),
    )
    for i,(key,mode,title,detail) in enumerate(panels):
        x=48+(i%3)*510
        y=226+(i//3)*383
        g.rounded_rectangle((x,y,x+484,y+362),radius=16,fill=white)
        txt(x+18,y+18,title,24,dark,True)
        sample=pictures.get((key,mode)) or next((v for (k,_),v in pictures.items() if k==key),None)
        if sample is None:
            continue
        r,_,preview=sample
        txt(x+464,y+20,ACTION[r["action"]],22,INK[r["action"]],True,"rt")
        # Uniform scaling, letterbox instead of cropping the camera field.
        g.rectangle((x+18,y+58,x+466,y+302),fill="#142930")
        h=244
        w=round(preview.width*h/preview.height)
        thumb=preview.resize((w,h),Image.Resampling.NEAREST)
        img.paste(thumb,(x+242-w//2,y+58))
        txt(x+18,y+319,detail,19,"#415c69")
        txt(x+465,y+319,f'#{r["index"]:03d}',18,"#657d85",False,"rt")
    for i,(label,colour) in enumerate((("通道内回波","#12727c"),("达到危险阈值","#f53f46"),("待复核区域","#eda526"))):
        x=54+218*i
        g.rounded_rectangle((x,1012,x+17,1029),radius=4,fill=colour)
        txt(x+28,1009,label,19)
    txt(1550,1008,"每幅图均为程序输出，编号对应逐帧 CSV",19,"#415c69",False,"rt")
    g.line((48,1051,1552,1051),fill="#c9d8dc",width=2)
    txt(50,1071,"复核时维持零速，需人工检查。合成样本不能证明实机安全，透明物、视野外障碍与制动距离需另行核实。",20,"#425f6b")
    img.save(path,optimize=True)


STYLE="""
*{box-sizing:border-box}body{margin:0;background:#f1f5f5;color:#142e39;font:16px/1.62 "Microsoft YaHei",sans-serif}
main{max-width:1260px;margin:auto;padding:0 26px 48px}header{background:#102c37;color:white;padding:30px max(26px,calc((100% - 1208px)/2))}
header b{font-size:14px;color:#83e2c7;letter-spacing:.12em}h1{font-size:clamp(26px,4.5vw,40px);line-height:1.25;margin:11px 0}
h2{margin:28px 0 10px;font-size:23px}p{margin:.55em 0}small,.note{color:#47636e;font-size:14px}
header p{color:#b9d2d9;margin:0}.metrics,.photos{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:18px 0}
article,.box,details{background:white;border:1px solid #d9e5e7;border-radius:12px;padding:16px}article strong{font-size:29px;display:block;line-height:1.6}
strong{font-weight:700}article p{font-size:14px;margin:2px 0;color:#3f5864}
.box{overflow:auto}table{border-spacing:0;width:100%;font-size:14px;text-align:left}
th,td{padding:9px 12px;white-space:nowrap;border-bottom:1px solid #e5edef;font-variant-numeric:tabular-nums}
th{background:#eaf1f2;font-weight:600}tr:last-child td{border:0}.flag{background:#fff2eb}
.BLOCK,.warn{color:#b63346}.CLEAR{color:#007c60}.CHECK{color:#985500}.NONE{color:#5f7682}
button,select{color:#16333c;font:inherit;border:1px solid #abc4c7;border-radius:6px;padding:6px 12px;background:white;cursor:pointer}
button.active{background:#145764;color:#fff;border-color:#145764}nav{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
summary{cursor:pointer}details{margin:10px 0}details summary b{font-size:17px}figure{margin:0}figcaption{font-size:14px;color:#435d68}
img{max-width:100%;display:block}figure img{width:100%;max-width:580px;background:#142930;image-rendering:pixelated;border-radius:6px}
.pad{margin:24px 0}a{color:#056b69}code{color:#164a55}
@media print{nav{display:none}details,article,.photos{break-inside:avoid}.box{overflow:visible}table{font-size:10px}th,td{padding:3px}}
"""


def picture(image, photo=False):
    data=BytesIO()
    if photo:
        image.save(data,format="JPEG",quality=88,optimize=True)
        return "data:image/jpeg;base64,"+base64.b64encode(data.getvalue()).decode("ascii")
    image.save(data,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(data.getvalue()).decode("ascii")


def metrics(items):
    return '<div class="metrics">'+''.join(
        f'<article>{escape(k)}<strong>{escape(v)}</strong><p>{escape(d)}</p></article>'
        for k,v,d in items)+'</div>'


def stat(rows,name,percentile=50,suffix="",factor=1.):
    vals=[r[name] for r in rows if r[name] is not None]
    return ("%.2f"%(factor*np.percentile(vals,percentile))+suffix) if vals else "—"


def overview(rows,fig):
    cases=list_cases(rows)
    old,now=comparison(rows)
    n=summary(rows)
    def paired(k):
        return str(n[k]) if old["n"]!=len(rows) else f'{old[k]} → {now[k]}'
    risk=[r for r in rows if r["truth"]=="BLOCK"]
    unknown=[r for r in rows if r["truth"]=="CHECK"]
    miss=[r for r in risk if r["action"]=="CLEAR"]
    blind=[r for r in unknown if r["action"]=="CLEAR"]
    out=metrics([
        ("应拦截却判畅通",paired("miss"),f'共 {n["need"]} 帧含障碍或需复核'),
        ("应畅通却被拦截",paired("extra"),f'共 {n["allowed"]} 帧预计畅通'),
        ("要求停车复核",paired("review"),"包含有障碍但深度覆盖不足的帧"),
        ("逐帧输入",str(len(rows)),f"{len(cases)} 组固定对照与随机复测")])
    if old["n"]==len(rows):
        out+="<p>箭头左边是改动前，右边是当前结果。每帧都核对了原始深度和标定的摘要。每一帧独立计数，连续帧不代表独立事故。</p>"
    else:
        out+="<p>部分输入和留存基线不同，顶部仅显示当前结果，不做未经核对的对比。</p>"
    out+=f'<p>当前有障碍的 {len(risk)} 帧中，{len(miss)} 帧判为畅通。应复核的 {len(unknown)} 帧中，{len(blind)} 帧判为畅通。'
    out+="拦截包括检出障碍和要求复核，两种结果都不允许继续直行。</p>"
    out+="<h2>仍需解决的情况</h2><div class='box'>"
    for name,subset in cases.items():
        discrepancies=[r for r in subset if (r["truth"]=="CLEAR")!=(r["action"]=="CLEAR")]
        if discrepancies:
            out+=f'<p><b>{escape(name)}</b>　{len(discrepancies)} / {len(subset)} 帧与预期不符。{escape(subset[0]["note"])}。</p>'
    risky=[r for r in rows if r["group"]=="随机复测" and r["truth"]=="BLOCK"]
    out+=f'<p>另有 {sum(r["action"]=="CHECK" for r in risky)} / {len(risky)} 帧随机正前障碍或细柱触发复核。障碍仍可见，缺测使程序无法确认绕行空间。</p></div>'
    out+="<h2>怎么看识别画面</h2><p>青色是通道内实际测得的点，红色是满足阈值的点，橙色提示待复核。没有上色的地方并不等于可以通行。</p>"
    out+='<img src="'+fig+'" alt="六组有代表性的程序输出" loading="lazy">'
    return out

def recording(rows,title,cal,source,target):
    live=[r for r in rows if r["source"]=="recording"]
    ref=[r for r in rows if r["source"]=="reference"]
    first=live[0]
    desc=escape(first["note"])
    out=f'<p class="pad"><strong>{escape(title)}</strong>　{desc}。</p>'
    out+=metrics([
        ("原始深度",f'{first["width"]} × {first["height"]}',f'{len(live)} 帧录制，内参来自同帧 CameraInfo'),
        ("有效像素比例",stat(live,"valid_ratio",suffix="%",factor=100),"逐帧全图占比的中位数，排除 0 与 65535"),
        ("门区有效比例",stat(live,"gate_valid_ratio",suffix="%",factor=100),"有门区投影时统计。不能代替局部分块保护"),
        ("帧间变化",stat(live,"abs_change_p95_mm",suffix=" mm"),"相邻有效像素差的第 95 百分位，再取各帧中位数")])
    out+=f'<p>内参 fx / fy 为 {first["fx"]:.2f} / {first["fy"]:.2f} px，主点为 ({first["cx"]:.2f}, {first["cy"]:.2f})。保存帧间隔中位数为 {stat(live,"interval_ms",suffix=" ms")}，受录制限频影响。相机或场景若发生移动，帧间变化包含真实运动。</p>'
    if cal is None:
        return out+'<p class="warn">录像未带安装标定。此次只计算原始数据质量，未套用模拟安装值。提供同次测量的 lab_calibration.json 可继续计算通道结果。</p>'
    out+=f'<p>安装标定来自{escape(source)}。光心高度 {cal.camera_height_m:.3f} m，前向偏移 {cal.camera_forward_m:+.3f} m，右向偏移 {cal.camera_right_m:+.3f} m，俯仰 {cal.pitch_down_deg:+.2f}°，偏航 {cal.yaw_right_deg:+.2f}°，横滚 {cal.roll_right_down_deg:+.2f}°，通道半宽 {cal.half_width_m:.3f} m。</p>'
    out+='<h2>逐帧结果</h2><div class="box"><p><b>原始录像　</b>'+counts_text(live)+'</p>'
    if ref:
        out+='<p><b>同参数模拟　</b>'+counts_text(ref)+'。参照画面用相同内参和安装参数重绘，仅包含理想场景。</p>'
    if target is not None:
        s=summary(live)
        out+=f'<p>按用户标注，应拦截却判畅通 {s["miss"]} 帧，应畅通却被拦截 {s["extra"]} 帧。标注适用于整段，须保持场景静止且无其他障碍。</p>'
    out+=f'<p>拟合平面相对名义地面的倾角中位数 {stat(live,"plane_deg",suffix="°")}，截距中位数 {stat(live,"plane_intercept_mm",suffix=" mm")}。地面、站姿和相机安装都能影响读数。</p></div>'
    if target:
        samples=[r for r in live if r["probe_error_mm"] is not None]
        abs95=(f'{np.percentile([abs(r["probe_error_mm"]) for r in samples],95):.1f} mm' if samples else "—")
        out+="<h2>已知距离纸箱对照</h2>"
        out+=metrics([("标注距离",f"{target:.3f} m","从机身最前缘量到正面"),
                      ("录像测距",stat(live,"probe_m",suffix=" m"),f'{len(samples)} / {len(live)} 帧有效'),
                      ("有符号偏差",stat(live,"probe_error_mm",suffix=" mm"),"正值表示相机估得更远"),
                      ("绝对偏差 P95",abs95,"不是统计安全余量或制动距离")])
        out+=f'<p>只为测距对照，按参考距离投影正面中央宽 12 cm、离地 10–20 cm 的区域。至少 16 点且有效占比 ≥ 50% 才取前向距离中位数。参照模拟值 {stat(ref,"probe_error_mm",suffix=" mm")}。纸箱偏移、遮挡或反光都会干扰读数，结果不自动写入标定。</p>'
    return out


def details(rows,pictures):
    out='<h2>按场景查看</h2><nav>'
    for code,text in (("all","全部"),("error","误判"),("check","需复核"),("hit","检出障碍"),("free","判为畅通")):
        out+=f'<button data-set="{code}" class="{"active" if code=="all" else ""}">{text}</button>'
    out+='</nav><p class="note">点击每行查看该组不同判定的第一帧。表中编号对应同目录的「逐帧结果.csv」。</p><section id="groups">'
    for key,subset in list_cases(rows).items():
        first=subset[0]
        error=any(r["truth"]!="NONE" and (r["truth"]=="CLEAR")!=(r["action"]=="CLEAR") for r in subset)
        classes="error flag " if error else ""
        classes+=" ".join(name for code,name in (("CHECK","check"),("BLOCK","hit"),("CLEAR","free"))
                          if any(r["action"]==code for r in subset))
        keytext=escape(key)
        want=TRUTH[first["truth"]]
        out+=f'<details class="{classes}"><summary><b>{keytext}</b>　{want}　·　{counts_text(subset)}</summary>'
        out+='<p>'+escape(first["note"])+'</p>'
        if all(r["prior"] for r in subset):
            prior=Counter(r["prior"] for r in subset)
            out+='<p class="note">改动前　'+"　".join(f"{ACTION[n]} {prior[n]}" for n in ("CLEAR","BLOCK","CHECK"))+'</p>'
        reasons=Counter(r['reason'] for r in subset)
        out+='<p>'+"　".join(f"{escape(reason)} × {count}" for reason,count in reasons.items())+'</p>'
        for code in ("CHECK","BLOCK","CLEAR","NONE"):
            if (key,code) not in pictures:
                continue
            r,rgb,view=pictures[key,code]
            mark=f'#{r["index"]:03d}　{ACTION[code]}　{escape(r["reason"])}'
            if r["hit_forward_m"] is not None:
                mark+=f'　前向 {r["hit_forward_m"]:.3f} m　高度 {r["hit_height_m"]:.3f} m'
            if r["side"]:
                mark+="　候选方向 "+r["side"]
            out+=f'<strong class="{code}">{mark}</strong><div class="photos">'
            left="原始深度 · 0–5 m 灰度" if r["source"]=="recording" or r["display"]=="gray" else "模拟相机 · 可见光"
            right="程序输出 · 三维通道" if code!="NONE" else "缺少标定 · 仅展示灰度"
            for name,bitmap in [(left,rgb),(right,view)]:
                url=picture(bitmap,photo=(bitmap is rgb and r["display"]=="rgb"))
                out+=f'<figure><img loading="lazy" alt="{keytext} {name}" src="{url}"><figcaption>{name}</figcaption></figure>'
            out+='</div>'
        out+='</details>'
    return out+'</section><p id="none" hidden>本次没有此类结果。</p>'


def write_report(folder,rows,pictures,recording_info=None,survey=None):
    title="四组静止测距对照" if survey else "实机录像与同参数模拟" if recording_info else "一米通道压力测试"
    tag="只读回放" if recording_info or survey else "离线实验"
    html=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{STYLE}</style><body>'
    html+=f'<header><b>LITE3　/　{tag}　/　深度相机</b><h1>{title}</h1><p>前向距离从机身最前缘起算　·　危险阈值 1 米　·　离地至少 10 厘米</p></header><main>'
    if survey:
        from camera_survey import overview as group_overview
        html+=group_overview(**survey)
    elif recording_info:
        html+=recording(rows,**recording_info)
    else:
        frame_sheet(folder/"相机实验.png",rows,pictures)
        with Image.open(folder/"相机实验.png") as fig:
            html+=overview(rows,picture(fig))
    html+='<p>“检出”表示原始深度满足障碍条件且本帧通过覆盖检查。“复核”表示深度证据不足或几何判断冲突，自动控制应锁停。即使已看见部分障碍，也可能需要复核。</p>'
    html+=details(rows,pictures)
    html+='<h2>解读范围</h2><p>检测仅接收 16 位毫米深度、相机内参与安装参数。可见光画面仅供对照。不会发送速度、重演运动或依据场景中的物体名称作决定。</p>'
    if not recording_info and not survey:
        html+='<p>原生渲染默认 384×288。宽幅对照为 848×480、假设焦距 450 px。双目误差、遮挡、落差等均为合成扰动，未实测拟合 D435i。外参对照故意保留错误配置。试验帧是针对具体故障的抽样，不能估算真实事故概率。</p>'
    html+='<p>不代表可靠的悬崖、透明表面或视野外障碍检测。现场须独立核对急停、失联停车、机身外廓与实际制动距离。危险阈值不等于最终停车距离。</p>'
    html+='<p class="note">同目录可用表格程序打开逐帧结果.csv。truth / action 分别为预期与当前单帧判定，signal 为原始危险信号，prior 仅在输入摘要匹配时显示。空值表示该项无法计算。</p></main>'
    html+="""
<script>
const cards=[...document.querySelectorAll('details')];
document.querySelectorAll('button[data-set]').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('button').forEach(el=>el.classList.toggle('active',el===b));
 let any=false;
 cards.forEach(el=>{el.hidden=b.dataset.set!=='all'&&!el.classList.contains(b.dataset.set);any=any||!el.hidden});
 document.getElementById('none').hidden=any;
});
</script></body></html>"""
    (folder/"相机实验.html").write_text(html,encoding="utf8")
