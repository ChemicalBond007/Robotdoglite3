"""Offline regressions for the moving world, guard, depth views and probe."""
from dataclasses import replace
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from sim_world import CAL, K, Experiment, PRESETS, RobotPose, Scene, camera_messages, sensor_pose, stereo_observation, virtual_camera, near_stool_layout
from horizon_distance import inspect_pair, make_preview
from sim_views import CAM_MODES, CAM_RECT, camera_view, dashboard_image, pick_pixel
from gauge_reader import read_gauges
from gauge_board import paper_face, plates, STATIONS
from field_vision import read_field


def run():
    expected = ("CLEAR", "CLEAR", "CLEAR", "DANGER", "CLEAR", "CLEAR", "UNKNOWN", "CLEAR", "CLEAR","CLEAR","CLEAR","CLEAR")
    assert len(PRESETS) == len(expected)
    for name, state in zip(PRESETS, expected):
        sim = Experiment(replace(PRESETS[name]))
        assert sim.result.state == state, (name, sim.result.reason)
    sim = Experiment(Scene())
    for _ in range(100):
        sim.step()
    assert sim.guard.state == "STOPPED" and sim.result.state == "DANGER"
    assert abs(sim.travelled-.45) < 1e-6 and abs(sim.result.forward_m-1) < .001
    f,r,h = sim.measure(*sim.result.pixel)
    np.testing.assert_allclose((f,r,h),(sim.result.forward_m,sim.result.right_m,sim.result.height_m),atol=1e-6)
    before = sim.travelled
    sim.scene.height = 0.
    sim.step()
    assert sim.travelled == before and sim.guard.state == "STOPPED"
    sim.reset()
    assert sim.travelled == 0 and sim.guard.state == "WAITING"
    for _ in range(18):
        sim.step()
    assert sim.guard.state == "FORWARD"
    sim.scene.dropout = True
    sim.step()
    assert sim.guard.state == "STOPPED" and sim.result.state == "UNKNOWN"
    assert sim.measure(128,96) is None
    for mode in CAM_MODES:
        dashboard_image(sim,mode)
    sim = Experiment(Scene(spikes=True))
    assert np.any(sim.filtered[3])
    chair = Experiment(replace(PRESETS["实验室圆凳"]))
    blank = Experiment(Scene(height=0.))
    # Open space between legs must reveal the scene behind; the seat and legs have depth.
    v,u = np.where(chair.raw+20 < blank.raw)
    assert len(u)>100 and np.ptp(u)>15
    mid = (int(v.min()+.55*np.ptp(v)), int((u.max()+u.min())/2))
    assert chair.raw[mid]==blank.raw[mid]
    assert np.any(np.any(chair.rgb[v,u] != blank.rgb[v,u],axis=1))
    for _ in range(90):
        chair.step()
    assert chair.guard.state=="STOPPED" and .98 <= chair.result.forward_m <= 1.00001
    assert chair.result.height_m >= .10
    edge = np.full((40,60),4000,np.uint16)
    edge[:,:30] = 1000
    measured = stereo_observation(edge,5)
    assert np.all(measured[:,30:33]==0)
    assert np.std(measured[:,40:]) > np.std(measured[:,:20])*4
    np.testing.assert_array_equal(measured,stereo_observation(edge,5))
    side = Experiment(replace(PRESETS["通道外近物"]))
    assert side.result.state=="CLEAR"
    image,info = camera_messages(side.raw,7)
    bad_info = replace_header(info)
    try:
        inspect_pair(image,bad_info,CAL)
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched depth/info stamps accepted")
    run = Experiment(Scene(height=0.,gait=True))
    for _ in range(20):
        run.step()
    assert run.guard.state=="FORWARD" and run.velocity>0
    ideal,_ = virtual_camera(Scene(height=0.),run.travelled,run.frame)
    assert np.any(ideal!=run.raw)
    run.imu_missing = True
    for _ in range(5):
        run.step()
    assert run.result.state=="CLEAR" and run.guard.state=="STOPPED" and "imu" in run.guard.reason
    assert run.velocity==0 and run.records[-1]["imu_missing"]
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"run.csv"
        run.save_csv(path)
        with path.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==run.frame+1 and rows[-1]["control"]=="STOPPED"
        assert [int(row["frame"]) for row in rows]==list(range(len(rows)))
    l,t,r,b = CAM_RECT
    for mode in CAM_MODES:
        assert pick_pixel(l-1,t,mode) is None
        assert pick_pixel(l,t,mode)==(None if mode=="三维点云" else (0,0))
    before = (side.frame,side.guard.state,side.travelled,len(side.records))
    assert camera_view(side,"彩色相机").tobytes()==side.rgb.tobytes()
    np.testing.assert_array_equal(camera_view(side,"三维通道避障"),make_preview(side.raw,side.result))
    assert pick_pixel(r-.01,b-.01,"三维通道避障")==(side.raw.shape[1]-2,side.raw.shape[0]-2)
    assert pick_pixel(r-.01,b-.01,"原始深度")==(side.raw.shape[1]-1,side.raw.shape[0]-1)
    assert before==(side.frame,side.guard.state,side.travelled,len(side.records))
    # A fixed box first faces the robot, then moves out of its path by changing only the dog.
    box = Scene(distance=.85)
    frontal = Experiment(box)
    shifted = Experiment(box,RobotPose(right=.6))
    turned = Experiment(box,RobotPose(heading_deg=45))
    assert (frontal.result.state, shifted.result.state, turned.result.state)==("DANGER","CLEAR","CLEAR")
    assert not np.array_equal(frontal.raw,turned.raw) and not np.array_equal(frontal.rgb,shifted.rgb)
    # Reproject the triggering pixel from an oblique pose into the stationary box.
    angled = Experiment(box,RobotPose(-.5,0,29))
    u,v = angled.result.pixel
    sensor = sensor_pose(box,0,angled.robot_pose)
    ray = np.array([(u-K.cx)/K.fx,(v-K.cy)/K.fy,1])
    x,y,z = ray*(angled.raw[v,u]/1000) @ sensor[1:] + sensor[0]
    assert abs(x)<=box.width/2+.001 and box.distance-.001<=y<=box.distance+box.width+.001
    assert .099<=z<=box.height+.001
    # A right turn points at the box's left face, at world X = .40 - .12/2.
    cross = Experiment(Scene(distance=.85,lateral=.40),RobotPose(-.89,.9,90))
    for _ in range(120):
        cross.step()
    assert cross.guard.state=="STOPPED" and abs(cross.result.forward_m-1.)<.001
    assert abs(cross.robot_pose.right-(-.66))<.001 and abs(cross.robot_pose.forward-.9)<1e-6
    assert cross.records[-1]["robot_heading_deg"]==90
    assert abs(cross.records[-1]["robot_room_x_m"]-cross.robot_pose.right)<1e-5
    cross.reset()
    assert cross.robot_pose==cross.start_pose and cross.frame==0 and cross.result.state=="CLEAR"
    check_dials()
    check_field()
    check_editor()
    check_retreat()
    check_lighting()
    check_playback()
    check_detours()
    check_stool_passage()
    check_near_starts()
    check_lab_missions()
    print("PASS: layouts, lighting, gait and playback, camera views, stop and drive, left/right detours, near starts, finite lab missions, blocked paths, sensor faults, editor, dials, field vision and CSV")


def check_retreat():
    from scene_objects import from_layout
    from sim_views import stop_text
    sc=replace(PRESETS["单障绕行"])
    sc.objects=from_layout(sc)
    sim=Experiment(sc,RobotPose(.494,.35,98.),avoid=True)
    sim.travelled=7.27
    sim.inspections["A"]="正常"
    sim.step(advance=False)
    assert sim.can_retreat and stop_text(sim)=="未确认地面"
    assert sim.guard.state=="STOPPED" and sim.auto_command==(0.,0.)
    blocked=sim.robot_pose
    previous=sim.records[-1].copy()
    sim.step()
    sim.drive(0,.04,0)
    assert sim.robot_pose==blocked and sim.records[-1]==previous
    sim.drive(0,-.045,0)
    assert sim.guard.state=="WAITING" and sim.result.state=="CLEAR"
    assert sim.inspections["A"]=="正常" and sim.records[-2]==previous
    assert abs(sim.travelled-7.315)<1e-6 and sim.auto_command==(0.,0.)
    sim.reset()
    sim.drive(0,0,0)
    sim.drive(.045,0,0)
    assert sim.robot_pose!=blocked and sim.can_retreat and sim.result.state=="DANGER"
    assert sim.auto_command==(0.,0.)
    # Do not reinterpret camera/IMU failures or a completed task as a front stop.
    for fault in ("深度窄缺口","孤立近点","地面无回波","地面异常低","深度饱和"):
        test=Experiment(Scene(height=0.,fault=fault),avoid=True)
        test.step(advance=False)
        assert test.guard.state=="STOPPED" and not test.can_retreat, fault
        test.drive(0,-.045,10)
        assert test.robot_pose==test.start_pose
    for fault in ("imu_missing","dropout","done"):
        sim.reset()
        if fault=="imu_missing": sim.imu_missing=True
        if fault=="dropout": sim.scene.dropout=True
        if fault=="done": sim.guard.stop("已到达")
        sim.step(advance=False)
        assert sim.guard.state=="STOPPED" and not sim.can_retreat
        sim.drive(0,-.045,10)
        assert sim.robot_pose==blocked and sim.travelled==0
        sim.scene.dropout=False


def check_lighting():
    from lab_camera import Orbit
    from scene_objects import LIGHTS, VISIBLE, X, from_layout
    from sim_views import world_view

    for contest in (False, True):
        scene = Scene(contest=contest)
        scene.objects = from_layout(scene)
        sim = Experiment(scene)
        orbit = Orbit.for_lighting(contest)
        picks = {}
        world_view(sim, orbit=orbit, pick_frame=picks)
        for lamp in LIGHTS:
            assert np.any(picks["ids"] == lamp), (contest, lamp)
            original = scene.objects[lamp].copy()
            for field, value in ((VISIBLE, 0), (X, -original[X])):
                scene.objects[lamp, field] = value
                depth, rgb = virtual_camera(scene, sim.travelled, sim.frame)
                np.testing.assert_array_equal(depth, sim.raw)
                changed = np.any(rgb != sim.rgb, axis=2)
                assert changed.mean() > .01, (contest, lamp, field, changed.mean())
                scene.objects[lamp] = original


def check_playback():
    from lab_camera import Orbit
    from playback import Playback
    from scene_objects import DOG
    from sim_views import world_view
    from sim_world import DT, REST, advance_gait

    # At a fixed pose, stepping the gait must change the rendered body outline.
    sim = Experiment(Scene(height=0.), RobotPose(heading_deg=179.))
    picks = {}
    motion = advance_gait(REST, .25, 0., 0.)
    world_view(sim, orbit=Orbit(), pick_frame=picks, interactive=True)
    standing = picks["ids"] == DOG
    world_view(sim, orbit=Orbit(), pick_frame=picks, interactive=True,
               presentation=(sim.robot_pose, motion))
    assert standing.any() and np.count_nonzero(standing != (picks["ids"] == DOG)) > 10

    player = Playback(sim)
    try:
        player.submit(1., (0., 0., 2.))
        player.pending.result(timeout=10)
        assert player.commit(1.)
        halfway, gait = player.sample(1. + .5*DT)
        assert abs(abs(halfway.heading_deg) - 180.) < 1e-6
        assert sim.robot_pose.heading_deg == -179. and 0. < gait[1] < sim.motion[1]
        # A completed worker exposure can still be stale when the user pauses.
        previous = (sim.robot_pose, sim.frame, len(sim.records))
        player.submit(2., (0., 0., 5.))
        player.pending.result(timeout=10)
        player.freeze()
        assert not player.commit(2.)
        assert (sim.robot_pose, sim.frame, len(sim.records)) == previous
        pose, gait = player.sample(2.)
        assert pose == sim.robot_pose and gait[1:] == REST[1:]
    finally:
        player.close()


def check_detours():
    from walk_until_1m import DetourGuard, odometry_pose
    from scene_objects import from_layout, POST, STOOLS
    from types import SimpleNamespace as Msg

    for scene, side in [(replace(PRESETS["单障绕行"]), -1),
                        (Scene(lateral=-.14, single_obstacle=True), 1)]:
        sim = Experiment(scene, avoid=True)
        for _ in range(650):
            sim.step()
            if sim.navigator.completed or sim.guard.state == "STOPPED":
                break
        assert sim.navigator.completed == 1, (sim.guard.reason, sim.robot_pose)
        assert abs(sim.robot_pose.right) < .04 and abs(sim.robot_pose.heading_deg) < 1.5
        assert sim.robot_pose.forward > scene.distance + scene.width
        phases = {(r["avoidance_phase"], r["avoidance_side"]) for r in sim.records}
        assert all((stage, side) in phases for stage in ("LOOK_OUT", "OUT", "PASS", "MERGE"))
        assert all(r["virtual_vx_mps"] == 0 for r in sim.records if r["detector"] != "CLEAR")
        assert all(r["virtual_vx_mps"] == 0 for r in sim.records if abs(r["virtual_yaw_deg_s"]) > 8)
        for r in sim.records:
            angle = np.radians(r["robot_heading_deg"])
            pivot_x = r["robot_room_x_m"] - .27*np.sin(angle)
            pivot_y = r["robot_room_y_m"] - .27*np.cos(angle)
            dx = max(abs(pivot_x-scene.lateral)-scene.width/2, 0.)
            dy = max(abs(pivot_y-scene.distance-scene.width/2)-scene.width/2, 0.)
            assert np.hypot(dx, dy) > .34  # Encloses the simulated chassis footprint.
        sim.step()
        assert sim.velocity > 0

    blocked = Experiment(Scene(width=2.7, height=.35, distance=1.30), avoid=True)
    for _ in range(110):
        blocked.step()
    assert blocked.guard.state == "STOPPED" and blocked.auto_command == (0., 0.)
    assert blocked.robot_pose.forward <= .31 and abs(blocked.robot_pose.right) < .001

    barrier = Scene(height=0., single_obstacle=True)
    barrier.objects = from_layout(barrier)
    for key, x in zip((*STOOLS, POST), (-1., -.36, .28, .92)):
        barrier.objects[key] = (1, x, 1.34, 0., .63, .12)
    sim = Experiment(barrier, avoid=True)
    for _ in range(80):
        sim.step()
    assert sim.result.state == "DANGER" and sim.navigator.reason == "两侧均无可用通道"
    assert sim.auto_command == (0., 0.) and sim.robot_pose.heading_deg == 0.

    failure = Experiment(replace(PRESETS["单障绕行"]), avoid=True)
    while failure.frame < 150 and failure.navigator.phase != "OUT":
        failure.step()
    assert failure.navigator.phase == "OUT"
    clear_frame = failure.result
    failure.scene.dropout = True
    failure.refresh_board(geometry_changed=True)
    at_stop = failure.robot_pose
    assert failure.guard.state == "STOPPED" and failure.auto_command == (0., 0.)
    failure.scene.dropout = False
    failure.step()
    assert failure.robot_pose == at_stop and failure.guard.state == "STOPPED"

    guard = DetourGuard(0.)
    for i in range(18):
        t = i*.1
        ns = (i+1)*100_000_000
        if i < 12:
            guard.fresh("odom", ns, ns, t)
        guard.fresh("imu", ns, ns, t)
        guard.depth(clear_frame, ns, ns, t)
        guard.tick(t)
    assert guard.state == "STOPPED" and "odom" in guard.reason

    msg = Msg(header=Msg(frame_id="odom"),pose=Msg(pose=Msg(position=Msg(x=2.,y=3.),
              orientation=Msg(x=0.,y=0.,z=.5**.5,w=.5**.5))))
    pose = odometry_pose(msg,.27)
    np.testing.assert_allclose((pose.right,pose.forward,pose.heading_deg),(-3.27,2.,-90.),atol=1e-6)


def assert_stool_clearance(sim):
    from scene_objects import STOOLS, X, Y, WIDTH, VISIBLE
    # Independent ground truth, used only in the test. A rectangle encloses the
    # body and feet, and each stool is enclosed by an axis-aligned square.
    # Require a separating axis even after adding the configured side margin.
    stools = sim.scene.objects[list(STOOLS)]
    stools = stools[stools[:, VISIBLE] != 0]
    assert len(stools)
    for r in sim.records:
        theta = np.radians(r["robot_heading_deg"])
        ahead = np.array([np.sin(theta), np.cos(theta)])
        right = np.array([np.cos(theta), -np.sin(theta)])
        axes = np.array([ahead, right, [1., 0.], [0., 1.]])
        nose = np.array([r["robot_room_x_m"], r["robot_room_y_m"]])
        centre = nose - .31*ahead  # front +0.01 m through back -0.63 m
        robot_extent = .32*np.abs(axes @ ahead) + CAL.half_width_m*np.abs(axes @ right)
        relative = stools[:, [X, Y]] - centre
        stool_extent = stools[:, WIDTH, None]/2 * np.abs(axes).sum(axis=1)
        separation = np.abs(relative @ axes.T) - robot_extent - stool_extent
        assert np.all(separation.max(axis=1) > 0), (r["frame"], separation)
        assert r["virtual_vx_mps"] == 0 or r["detector"] == "CLEAR"


def check_stool_passage():
    from scene_objects import STOOLS, X, from_layout

    scene = replace(PRESETS["三凳窄通道"])
    scene.objects = from_layout(scene)
    sim = Experiment(scene, avoid=True)
    for _ in range(650):
        sim.step()
        if sim.navigator.completed or sim.guard.state == "STOPPED":
            break
    assert sim.navigator.completed == 1, (sim.guard.reason, sim.robot_pose)
    assert abs(sim.robot_pose.right) < .04 and abs(sim.robot_pose.heading_deg) < 1.5
    assert any(r["avoidance_phase"] == "PASS" and r["avoidance_side"] == 1 and
               r["robot_room_y_m"] > 2.11 for r in sim.records)
    assert_stool_clearance(sim)

    # Moving the low stool inward closes this passage; do not enter it.
    scene.objects[STOOLS[-1], X] = .81
    sim = Experiment(scene, avoid=True)
    for _ in range(250):
        sim.step()
        if sim.guard.state == "STOPPED":
            break
    assert sim.guard.state == "STOPPED" and sim.auto_command == (0., 0.)
    assert sim.robot_pose.forward < scene.distance


def check_near_starts():
    from scene_objects import STOOLS, Y
    from sim_views import stop_text

    # Mirror the competition screenshot. Reuse the simulated depth/odometry
    # pipeline without invoking field OCR during the repeated mirror test.
    sc=near_stool_layout(True)
    sc.objects[STOOLS[-1],Y]=-2.31

    class GeometryRun(Experiment):
        def record(self):
            self._targets=self._readings=()
            super().record()

    sim=GeometryRun(sc,RobotPose(*STATIONS["近凳起点"]),avoid=True)
    assert sim.result.state=="DANGER" and sim.result.right_m>0
    assert not sim.navigator.observed.any()
    before=sim.frame,sim.robot_pose
    preview=np.array(camera_view(sim,"任务地图"))
    assert np.any((preview==[248,139,79]).all(axis=2))
    assert not sim.navigator.observed.any() and before==(sim.frame,sim.robot_pose)
    for _ in range(650):
        sim.step()
        if sim.navigator.completed or sim.guard.state=="STOPPED":
            break
    assert sim.navigator.completed and abs(sim.navigator.x)<.04, sim.guard.reason
    assert any(r["avoidance_side"]==-1 and r["avoidance_phase"]=="PASS" for r in sim.records)
    assert_stool_clearance(sim)

    # A closer seat hides the openings at its edges. Do not extrapolate a lane.
    sc=near_stool_layout(False)
    sc.objects[STOOLS[-1],Y]=.84
    sim=Experiment(sc,avoid=True)
    for _ in range(25):
        sim.step()
    assert sim.guard.state=="STOPPED" and sim.auto_command==(0.,0.) and not sim.travelled
    assert sim.robot_pose==sim.start_pose
    assert "不足" in stop_text(sim)

    # The desk in the lab blocks a single straight merge. Check both turns.
    from scene_objects import from_layout
    sc=Scene(distance=1.25,stool=True,height=.34,width=.54,single_obstacle=True)
    sc.objects=from_layout(sc)
    sim=Experiment(sc,task="go")
    for _ in range(920):
        sim.step()
        if sim.guard.state=="STOPPED":
            break
    assert sim.navigator.arrived, sim.guard.reason
    assert any(r["avoidance_phase"]=="REFACE" for r in sim.records)
    assert_stool_clearance(sim)


def check_lab_missions():
    from scene_objects import LIGHTS, POST, VISIBLE, from_layout
    from sim_world import DT, TURN_TO_FRONT
    from lab_run import LabControl, LabMission
    from check_lab import sample

    def make_sim(name, task):
        sc = replace(PRESETS[name])
        sc.objects = from_layout(sc)
        if name == "空地":
            sc.objects[POST:LIGHTS.start, VISIBLE] = 0
        return Experiment(sc, task=task)

    def finish(sim,start_turn=False):
        # Send the same exposures and ROS-axis odometry through the real
        # control adapter. It must independently request identical twists.
        adapter = None if sim.frame else LabControl(LabMission(CAL,.45,TURN_TO_FRONT,sim.task),0.,
                                                    start_turn=start_turn)
        for _ in range(round(sim.navigator.timeout/DT) + 20):
            sim.step()
            if adapter:
                p = sim.robot_pose.advance(-TURN_TO_FRONT)
                vx,wz = sample(adapter,(sim.raw,K,sim.result),sim.frame*DT,
                               p.forward,p.right,p.heading_deg)
                np.testing.assert_allclose([vx,-np.degrees(wz)],sim.auto_command,atol=1.e-6)
                assert adapter.guard.state==sim.guard.state
                assert adapter.mission.arrived==sim.navigator.arrived
            if sim.guard.state == "STOPPED":
                break
        nav = sim.navigator
        assert sim.guard.state == "STOPPED", (sim.task, nav.phase, nav.y)
        assert sim.auto_command == (0., 0.)
        final = sim.records[-1]
        assert final["arrived"] == nav.arrived and final["task"] == sim.task
        np.testing.assert_allclose([final["goal_m"], final["progress_m"], final["cross_track_m"]],
                                   [nav.goal, nav.y, nav.x], atol=1e-5)
        assert all(row["progress_m"] <= nav.goal + .011 for row in sim.records)
        stopped = sim.robot_pose, sim.frame, len(sim.records)
        sim.step()
        assert stopped == (sim.robot_pose, sim.frame, len(sim.records))
        return nav

    step = make_sim("空地", "step")
    nav = finish(step)
    assert nav.arrived and nav.completed == 0
    np.testing.assert_allclose((nav.y, step.travelled, nav.x), (.50, .50, 0.), atol=1e-5)
    assert set(np.unique(nav.observed)) == {0, 1, 2}
    assert nav.map_rgb().shape == (*nav.observed.shape, 3)
    step.reset()
    assert not step.navigator.trail and not step.navigator.observed.any()

    blocked = make_sim("单障绕行", "step")
    nav = finish(blocked)
    assert not nav.arrived and blocked.result.state == "DANGER"
    assert .19 <= blocked.travelled <= .21 and nav.completed == 0
    assert all(row["virtual_yaw_deg_s"] == 0. for row in blocked.records)

    clear = make_sim("单障绕行", "go")
    nav = finish(clear)
    assert nav.arrived and nav.completed == 1, (clear.guard.reason, nav.y)
    assert 3.20 - 1e-6 <= nav.y <= 3.211 and clear.travelled > nav.y + .10
    assert abs(nav.x) < .04 and abs(nav.heading) < 1.5
    assert any(r["completed_detours"] == 1 and r["avoidance_phase"] == "CRUISE"
               for r in clear.records)
    assert_stool_clearance(clear)

    narrow = make_sim("三凳窄通道", "go")
    nav = finish(narrow)
    assert_stool_clearance(narrow)
    assert any(r["avoidance_phase"] == "PASS" and r["avoidance_side"] == 1
               for r in narrow.records)
    assert 3.20 - 1e-6 <= nav.y <= 3.211 and nav.arrived
    assert nav.completed == 1 and abs(nav.x) <= .04 and abs(nav.heading) <= 1.5

    # Full field rendering, using the screenshot pose and a real ROS-axis
    # adapter in lockstep. No ground-truth object data goes to either planner.
    near=Experiment(near_stool_layout(True),RobotPose(*STATIONS["近凳起点"]),task="go")
    np.testing.assert_allclose([near.result.forward_m,near.result.right_m,near.result.height_m],
                               [.863,-.058,.330],atol=.002)
    nav=finish(near,start_turn=True)
    assert nav.arrived and nav.completed==1 and abs(nav.x)<.04 and abs(nav.heading)<1.5
    assert 3.20-1e-6<=nav.y<=3.211
    first=next(i for i,r in enumerate(near.records) if r["virtual_vx_mps"]>0)
    assert all(r["detector"]=="CLEAR" for r in near.records[first-3:first+1])
    assert any(r["avoidance_side"]==1 and r["avoidance_phase"]=="PASS" for r in near.records)
    assert all(r["virtual_vx_mps"]==0 for r in near.records if r["detector"]!="CLEAR")
    assert not any(r["virtual_yaw_deg_s"] for r in near.records[:14])
    assert_stool_clearance(near)

    for fault in ("depth", "imu", "jump"):
        sim = make_sim("空地", "step")
        for _ in range(15):
            sim.step()
        assert sim.velocity > 0
        if fault == "depth":
            sim.scene.dropout = True
        elif fault == "imu":
            sim.imu_missing = True
        else:
            sim._pose = replace(sim.robot_pose, forward=sim.robot_pose.forward + .3)
        nav = finish(sim)
        assert not nav.arrived and sim.travelled < .15, (fault, sim.guard.reason)
        if fault == "jump":
            assert "跳变" in sim.guard.reason


def check_dials():
    expected = ["偏低","偏低","正常","正常","偏高","偏高"]
    for year in (2025,2026):
        sim = Experiment(Scene(gauges=True,height=0.,gauge_year=year))
        for angle in (0,45,90,180,270):
            sim.scene.gauge_rotations = (angle,)*6
            sim.refresh_board()
            assert [r.state for r in sim.gauge_readings]==expected, (year,angle)
        for number,state in enumerate(expected,1):
            assert [r.state for r in read_gauges(paper_face(year,number))]==[state]
            sim.scene.gauge_sample = number
            sim.refresh_board(geometry_changed=True)
            assert [r.state for r in sim.gauge_readings]==[state]
        assert sim.frame==0 and sim.travelled==0
    assert not read_gauges(Experiment(Scene(height=0)).rgb)
    assert not read_gauges(np.zeros_like(sim.rgb))
    # Blank the needle in the RGB observation while leaving the scale and scene intact.
    g = sim.gauge_readings[0]
    copy = sim.rgb.copy()
    y,x = np.ogrid[:copy.shape[0],:copy.shape[1]]
    rx,ry = .35*(g.box[2]-g.box[0]),.35*(g.box[3]-g.box[1])
    mask = ((x-g.centre[0])/rx)**2+((y-g.centre[1])/ry)**2<1
    copy[mask] = (216,215,208)
    assert [r.state for r in read_gauges(copy)]==["无法确认"]
    # Change one plate. Apparent size, ray picking and Z must follow its new physical plane.
    sim = Experiment(Scene(gauges=True,height=0))
    original = sim.gauge_readings
    sim.scene.gauge_rotations = (0,0,75,0,0,0)
    sim.scene.gauge_distances = (1.30,1.30,1.90,1.30,1.30,1.30)
    sim.refresh_board(geometry_changed=True)
    assert len(sim.gauge_readings)==6
    for item in sim.gauge_readings:
        u,v = (round(k/2) for k in item.centre)
        num = sim.gauge_at_pixel(u,v)
        assert num is not None
        assert item.state==expected[num-1]
        assert sim.raw[v,u]==(1900 if num==3 else 1300)
        before = original[num-1].box
        if num==3:
            assert item.box[2]-item.box[0]<.8*(before[2]-before[0])
        else:
            assert item.box==before
    # Moving the central plate into the straight path also reaches the depth controller.
    sim.scene.gauge_distances = (1.30,.85,1.90,1.30,1.30,1.30)
    sim.refresh_board(geometry_changed=True)
    sim.step()
    assert sim.result.state=="DANGER" and sim.guard.state=="STOPPED"

    # At fixed Z, a single A4 sheet and a sheet in the group subtend the same width.
    for sample in (0,3):
        sim=Experiment(Scene(gauges=True,height=0,gauge_sample=sample))
        for q in plates(sim.scene):
            np.testing.assert_allclose(q[4:6],[.297,.210])
            u=round(K.cx+K.fx*q[0]/1.30)
            v=round(K.cy-K.fy*(q[2]-CAL.camera_height_m)/1.30)
            row=sim.raw[v]==1300
            left=right=u
            while left>0 and row[left-1]: left-=1
            while right+1<len(row) and row[right+1]: right+=1
            assert abs(right-left+1-.297*K.fx/1.30)<1.5


def check_editor():
    from scene_objects import from_layout,STOOL,POST,VISIBLE,X,Y,HEIGHT,DIALS
    from lab_camera import Orbit
    from sim_views import world_view
    sc=replace(PRESETS["实验室圆凳"])
    sc.objects=from_layout(sc)
    sim=Experiment(sc)
    ids={}
    shot=sim.raw.copy()
    world_view(sim,orbit=Orbit(),pick_frame=ids)
    assert np.any(ids["ids"]==STOOL)
    sc.objects[STOOL,VISIBLE]=0
    sim.refresh_board(True)
    world_view(sim,orbit=Orbit(yaw=-.3,pitch=.8),pick_frame=ids)
    assert not np.any(ids["ids"]==STOOL) and np.any(sim.raw!=shot)
    # The same board and nearby obstacle can be present in either environment.
    sc.objects[POST]=[1,0,.75,0,.2,.3]
    sc.objects[DIALS.start,VISIBLE]=1
    for field in (True,False):
        sc.contest=field
        sim.refresh_board(True)
        assert sim.result.state=="DANGER"
        assert any(p[-1]==0 for p in plates(sc)) and sc.objects[POST,HEIGHT]>.29
    before=sim.robot_pose
    sim.drive(0,.04,0)
    assert sim.robot_pose==before
    sim.drive(0,-.05,0)
    assert sim.robot_pose.forward<before.forward
    from sim_world import TURN_TO_FRONT
    pivot=sim.robot_pose.advance(-TURN_TO_FRONT)
    travel=sim.travelled
    sim.drive(0,0,90)
    centre=sim.robot_pose.advance(-TURN_TO_FRONT)
    np.testing.assert_allclose([centre.right,centre.forward,sim.travelled],
                               [pivot.right,pivot.forward,travel],atol=1e-7)
    sim.drive(.05,0,0)
    assert abs(sim.robot_pose.forward-(pivot.forward-.05))<1e-5
    assert sim.records[-1]["drive_mode"]=="manual"
    sim.reset()
    assert sim.robot_pose==before


def check_field():
    sim=Experiment(Scene(contest=True,height=0),RobotPose(*STATIONS["出发区"]))
    assert sum(t.label=="锥桶" for t in sim.vision_targets)==2
    for name,coords in list(STATIONS.items())[1:]:
        sim.start_pose=RobotPose(*coords)
        sim.reposition()
        targets=sim.vision_targets
        if name=="抓取台":
            for label in ("红色长条","绿色长条"):
                assert sum(t.label==label and .85<t.depth<1.10 for t in targets)==2
        if name=="放置区":
            assert {t.label for t in targets if t.label in "ABCD"}==set("ABCD")
    assert sim.inspections==dict(A="正常",B="偏低",C="正常",D="偏高")
    assert len(sim.records)==len(STATIONS)
    assert not read_field(np.zeros_like(sim.rgb),sim.raw)
    # Change the visible printed identity at the same physical station.
    sim.scene.contest_letters=(3,1,2,0)
    sim.start_pose=RobotPose(*STATIONS["巡检南柜正面"])
    sim.reset()
    assert sim.inspections=={"D":"正常"}
    assert "D=正常" in sim.records[-1]["region_states"]


def replace_header(info):
    from types import SimpleNamespace
    return SimpleNamespace(**{**vars(info),"header":SimpleNamespace(
        frame_id=info.header.frame_id,stamp=SimpleNamespace(sec=0,nanosec=1))})


if __name__ == "__main__":
    run()
