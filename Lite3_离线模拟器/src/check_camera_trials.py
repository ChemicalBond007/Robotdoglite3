"""Regression checks for local capture transfer and deterministic camera trials."""
from dataclasses import replace, asdict
from pathlib import Path
import json
from tempfile import TemporaryDirectory

import numpy as np

from camera_trials import (CAL, K, Scene, Intrinsics, camera_messages, exposure, run,
                           evaluate, series, HERE, recorded)
from lab_capture import Recorder
from sim_world import Experiment, stereo_observation
from sensor_trials import FAULTS
from trial_report import summary


def write_capture(path, mount, k, raw, count=4, change=False):
    with path.open("xb") as f:
        recorder=Recorder(f,mount,10,8,"/leg_odom2")
        for i in range(count):
            info_k=replace(k,cx=k.cx+.5) if change and i else k
            image,info=camera_messages(raw,i,info_k)
            for topic,msg in (("depth",image),("info",info)):
                recorder.receive(topic,msg,(i+1)*100_000_000)
        assert recorder.count["saved"]==count


def check_replay():
    k=Intrinsics(848,480,441.7,444.5,423.4,238.7)
    cal=replace(CAL,camera_height_m=.385,pitch_down_deg=4.,yaw_right_deg=1.3,
                roll_right_down_deg=-1.,camera_right_m=.028,camera_forward_m=-.115)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        for target in (.90,1.20,0.):
            raw=exposure(Scene(target,0.,.30,.30) if target else Scene(height=0.),k,cal)[0]
            path=root/f"synthetic_{target}.l3cap"
            out=root/f"test_{target}"
            write_capture(path,cal,k,raw)
            result=run(out,path,target=target)
            assert len(result)==5 and result[-1]["source"]=="reference"
            assert all(r["fx"]==k.fx and r["width"]==848 for r in result)
            assert all(r["action"]==("BLOCK" if target==.9 else "CLEAR") for r in result)
            assert result[2]["interval_ms"]==100 and result[1]["abs_change_p95_mm"]==0
            if target:
                assert all(abs(r["probe_error_mm"])<1. for r in result)
            assert (out/"相机实验.html").is_file() and (out/"逐帧结果.csv").is_file()
        bare=root/"no_cal.l3cap"
        write_capture(bare,None,k,raw)
        result=run(root/"raw_only",bare)
        assert len(result)==4 and all(r["action"]=="NONE" for r in result)
        cfg=root/"measured.json"
        cfg.write_text(json.dumps(asdict(cal)),encoding="utf8")
        result=run(root/"cfg",bare,cfg,0.)
        assert len(result)==5 and all(r["action"]=="CLEAR" for r in result)
        change=root/"changed.l3cap"
        write_capture(change,cal,k,raw,change=True)
        truncated=root/"broken.l3cap"
        truncated.write_bytes(bare.read_bytes()[:-2])
        for bad in (change,truncated):
            try:
                list(recorded(bad,None,None))
            except ValueError:
                pass
            else:
                raise AssertionError("Damaged or inconsistent recording accepted")
    print("PASS: read-only capture, slanted 848x480 camera, reference projection, labelled distances, no-calibration fallback")


def check_survey():
    from camera_survey import SEQUENCE, compare
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        data=root/"survey"
        data.mkdir()
        shifted=replace(CAL,camera_forward_m=CAL.camera_forward_m-.020)
        for key,_,dist in SEQUENCE:
            sc=Scene(dist,0.,.30,.30) if dist else Scene(height=0.)
            raw=exposure(sc,K,shifted)[0]
            write_capture(data/(key+".l3cap"),CAL,K,raw,10)
        source=(data/"box99.l3cap").read_bytes()
        rows=run(root/"out",data)
        assert len(rows)==54
        before=[r for r in rows if r["group"]=="独立验证 99 cm" and r["source"]=="recording"]
        after=[r for r in rows if r["group"]=="99 cm 偏移试算"]
        assert len(before)==len(after)==10
        assert all(r["action"]=="CLEAR" and abs(r["probe_error_mm"]-20)<1 for r in before)
        assert all(r["action"]=="BLOCK" and abs(r["probe_error_mm"])<1 for r in after)
        assert source==(data/"box99.l3cap").read_bytes()
        empty=(data/"empty.l3cap").read_bytes()
        (data/"box90.l3cap").write_bytes(empty)
        _,_,info=compare(data,None)
        assert info["proposal"] is None and info["note"]
    print("PASS: 20 mm virtual mounting bias and held-out 99 cm replay; no write-back or fit on missing target")


def check_sensors():
    for fault in FAULTS:
        scene=Scene(height=0.,fault=fault)
        sim=Experiment(scene,task="go")
        sim.step(advance=False)
        assert sim.records[-1]["fault"]==fault
        if fault in ("深度窄缺口","孤立近点","地面无回波","地面异常低","深度饱和"):
            assert sim.guard.state=="STOPPED" and sim.auto_command==(0.,0.)
            assert sim.result.review_mask.any()
            scene.fault="无附加干扰"
            sim.refresh_board(geometry_changed=True)
            assert sim.guard.state=="STOPPED" and sim.auto_command==(0.,0.)
            sim.reset()
            assert sim.result.state=="CLEAR" and sim.guard.state=="WAITING"
        else:
            assert sim.result.state=="CLEAR",fault
    raw=np.full((8,10),65000,np.uint16)
    raw[:3,:3]=0
    raw[3:6,4:8]=65535
    stereo=stereo_observation(raw,17)
    assert not stereo[:3,:3].any() and not stereo[3:6,4:8].any()
    assert not np.any((stereo>0)&(stereo<1200))
    print("PASS: UI sensor faults, lock after recovery, saturated or missing stereo returns")


def check_bank():
    reference=json.loads((HERE/"trial_reference.json").read_text(encoding="utf8"))["cases"]
    rows,pictures=evaluate(series(),baseline=reference)
    assert len(rows)==sum(len(v) for v in reference.values())
    assert all(r["prior"] for r in rows), "Input changed, re-evaluate before quoting a comparison"
    for r in rows:
        if r["group"] in ("观测极限","外参对照"):
            continue
        if r["truth"]!="CLEAR":
            assert r["action"]!="CLEAR",r
        elif r["group"]!="步态边界":
            assert r["action"]=="CLEAR",r
        if r["truth"]=="CHECK":
            assert r["action"]=="CHECK",r
        if r["group"]=="随机复测" and r["truth"]=="BLOCK":
            assert r["signal"]=="DANGER",r
    known={r["case"] for r in rows if r["truth"]!="CLEAR" and r["action"]=="CLEAR"}
    assert known=={"后移 2 cm · 未修正","透明目标只回背景"}
    assert summary(rows)["extra"]<=summary(rows,"prior")["extra"]
    print("PASS: all matched prior inputs, current",summary(rows),"prior",summary(rows,"prior"))


if __name__=="__main__":
    check_replay()
    check_survey()
    check_sensors()
    check_bank()
