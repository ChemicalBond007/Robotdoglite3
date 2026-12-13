"""Compare the four stationary captures. All estimates are offline diagnostics."""
from dataclasses import replace
from html import escape
import numpy as np


SEQUENCE=(("empty","空地",0.), ("box90","纸箱 90 cm",.90),
          ("box120","纸箱 120 cm",1.20), ("box99","独立验证 99 cm",.99))


def _series(path, cfg, distance, name, camera, adjustment=0.):
    from camera_trials import recorded
    for t in recorded(path,cfg,distance):
        key=(t.k,t.cal)
        if camera and key!=camera[0]:
            raise ValueError("四段内参或安装标定不一致，请逐段查看，不能合并计算偏差")
        if not camera:
            camera.append(key)
        if adjustment and t.source=="reference":
            continue
        cal=t.cal
        if adjustment:
            cal=replace(cal,camera_forward_m=cal.camera_forward_m-adjustment/1000.)
        yield replace(t,group=name,cal=cal)


def _estimate(rows):
    errors=[r["probe_error_mm"] for r in rows if r["probe_error_mm"] is not None]
    if len(errors)<8 or len(errors)<.8*len(rows):
        raise ValueError("矩形中央缺测较多或有效帧不足，请核对姿态、距离和纸箱位置")
    med=float(np.median(errors))
    if abs(med)>50 or np.percentile(np.abs(np.asarray(errors)-med),90)>10:
        raise ValueError("偏差较大或波动明显，单一前后偏移不足以解释，请检查标定和场景")
    return med


def compare(folder,cfg):
    from camera_trials import evaluate
    paths=[folder/(key+".l3cap") for key,_,_ in SEQUENCE]
    if any(not path.is_file() for path in paths):
        raise ValueError("文件夹内应含 empty、box90、box120、box99 四个 .l3cap 文件。未录齐可单独拖入任意一段。")
    rows,pictures,camera,groups=[],{},[],{}
    def collect(path,distance,name,adjustment=0.):
        data,pics=evaluate(_series(path,cfg,distance,name,camera,adjustment),distance)
        for r in data:
            r["index"]+=len(rows)
            r["reference_m"]=distance
            r["trial_adjustment_mm"]=round(-adjustment,3)
        rows.extend(data)
        pictures.update(pics)
        groups[name]=[r for r in data if r["source"]=="recording"]
    for path,(_,name,dist) in zip(paths,SEQUENCE):
        collect(path,dist,name)
    k,cal=camera[0]
    proposal=None
    note=""
    if cal is None:
        note="采集时没有安装标定。仅统计原始质量，提供录制时的 lab_calibration.json 后可重新分析。"
    else:
        try:
            a=_estimate(groups["纸箱 90 cm"])
            b=_estimate(groups["纸箱 120 cm"])
            if abs(a-b)>12:
                raise ValueError("两个距离的中位偏差相差超过 12 mm，先检查深度比例、目标和卷尺基准")
        except ValueError as exc:
            note=str(exc)
        else:
            proposal=(a+b)/2.
            if abs(proposal)>=.01:
                collect(paths[-1],.99,"99 cm 偏移试算",proposal)
            else:
                note="两段的合并偏差小于 0.01 mm，无需重复试算。"
    info=dict(title=folder.name, groups=groups, proposal=proposal, note=note, k=k, cal=cal,
              source="指定文件" if cfg else "录制时内嵌配置")
    return rows,pictures,info


def overview(title,groups,proposal,note,k,cal,source):
    from trial_report import counts_text,stat,metrics
    live=[r for name,rs in groups.items() if name!="99 cm 偏移试算" for r in rs]
    out=metrics([("录制组",escape(title).replace("survey_",""),f"共 {len(live)} 帧原始记录，不含模拟和试算"),
                 ("同帧深度",f"{k.width} × {k.height}",f"fx {k.fx:.2f} · fy {k.fy:.2f} · cx {k.cx:.2f} · cy {k.cy:.2f}"),
                 ("合并测量偏差",f"{proposal:+.2f} mm" if proposal is not None else "未估算","仅用 90 与 120 cm 两段，正值表示估得较远")])
    out+="<p>场景与距离根据采集顺序标注。确保纸箱中心对准行进方向，整段无人遮挡，卷尺从机身最前缘起算。参考距离仅用于测量对比。</p>"
    if cal is not None:
        out+=f"<p>安装参数来自{source}，光心高度 {cal.camera_height_m:.3f} m，前向偏移 {cal.camera_forward_m:+.3f} m，右向偏移 {cal.camera_right_m:+.3f} m，俯仰 {cal.pitch_down_deg:+.2f}°，偏航 {cal.yaw_right_deg:+.2f}°，横滚 {cal.roll_right_down_deg:+.2f}°。</p>"
    out+="<h2>四段实测与独立验证</h2><div class='box'><table><thead><tr><th>静止场景</th><th>录像判断</th><th>有效深度</th><th>中央测距</th><th>偏差中位数</th><th>绝对偏差 P95</th><th>平面倾角</th></tr></thead><tbody>"
    for name,rs in groups.items():
        vals=[abs(r["probe_error_mm"]) for r in rs if r["probe_error_mm"] is not None]
        p95=f"{np.percentile(vals,95):.1f} mm" if vals else "—"
        out+='<tr><td>'+escape(name)+'</td><td>'+counts_text(rs)+'</td>'
        for cell in (stat(rs,"valid_ratio",factor=100,suffix="%"),stat(rs,"probe_m",factor=100,suffix=" cm"),
                     stat(rs,"probe_error_mm",suffix=" mm"),p95,stat(rs,"plane_deg",suffix="°")):
            out+="<td>"+cell+"</td>"
        out+="</tr>"
    out+="</tbody></table></div>"
    out+='<p>复核和检出均禁止继续直行。预计空地和 120 cm 畅通，90 cm 与 99 cm 应被拦截。最后一行偏移试算若存在，使用相同的 99 cm 录像。</p>'
    if note:
        out+='<p class="warn">'+escape(note)+'</p>'
    if "99 cm 偏移试算" in groups:
        base=groups["独立验证 99 cm"]
        test=groups["99 cm 偏移试算"]
        pairs=[(a["probe_error_mm"],b["probe_error_mm"]) for a,b in zip(base,test)
               if a["probe_error_mm"] is not None and b["probe_error_mm"] is not None]
        out+=f'<h2>同一段 99 cm 录像，如果只改前后位置</h2><p>将相机前向偏移在内存中改动 {-proposal:+.2f} mm 后重新计算。未改动实机文件。</p>'
        if len(pairs)>=8 and len(pairs)>=.8*len(base):
            before,after=np.median(np.abs(np.asarray(pairs)),axis=0)
            out+=f'<p>可配对 {len(pairs)} 帧，绝对偏差中位数从 {before:.2f} mm 变为 {after:.2f} mm。'
            out+=("试算使误差减小，仍需独立实测光心偏移。" if after<before else "试算没有改善独立样本，不建议套用。")+"</p>"
        else:
            out+='<p class="warn">有效配对太少，无法判断前后偏移是否合理。</p>'
        out+=f'<p>99 cm 误判畅通次数　{sum(r["action"]=="CLEAR" for r in base)} → {sum(r["action"]=="CLEAR" for r in test)}。安装偏航、标尺和深度系统偏差也可能造成此现象。</p>'
    out+='<p class="note">纸箱正面中央宽 12 cm、离地 10–20 cm。每帧需至少 16 个有效点且有效率 ≥ 50%。仅当两段各至少 8 帧且 80% 可测，中位偏差绝对值 ≤ 50 mm，偏离中位数的绝对值 P90 ≤ 10 mm，段间差 ≤ 12 mm 时，才试算两段中位偏差的平均值。这些是诊断筛选条件，不能据此授权运动。真实标定请用实测值。</p>'
    return out
