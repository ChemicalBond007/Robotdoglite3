"""Read-only diagnostics. No motion commands and no saved calibration."""
from pathlib import Path
from collections import Counter, deque
from functools import partial
import math, time, re, sys
import numpy as np
from corridor_geometry import Calibration
from floor_measure import measure
from horizon_distance import stamp_ns, CalibratedDepthStream
from lab_setup import CAL_FILE, BODY_FILE, load_settings
from lab_run import subscribers
from cruise_feedback import PoseMatch, check_bridge
from depth_fast import prepare, compare
from corridor_geometry import assess_3d
from motion_time import MotionTime
from walk_until_1m import odometry_pose

def config():
    here=Path.cwd()
    found=[]
    for d in [here, here.parent/'lite3_cruise',here.parent/'lite3_stop20', here.parent/'lite3_lab']+sorted(here.parent.glob('lite3_stop20_*')):
        if not d.is_dir() or d.is_symlink():
            continue
        try:
            settings=load_settings(d)
        except (OSError,ValueError,TypeError,KeyError) as err:
            if d==here:
                missing=[n for n in (CAL_FILE,BODY_FILE) if not (d/n).is_file()]
                print('配置缺少 '+' '.join(missing) if missing else '配置无法读取 '+str(err))
            continue
        if d==here:
            print('已读到两份配置，仍需与当前实机核对。')
            return settings
        found.append(str(d))
    if found:
        print('其它目录有完整配置，未套用',found)
    return None

def vendor():
    cpp=Path.home()/'lite_cog_ros2/transfer/src/transfer/src/Jetson2Motion.cpp'
    if not cpp.is_file():
        print('未找到厂商里程计源码')
        return
    rows=cpp.read_text(encoding='utf-8',errors='replace').splitlines()
    picked=[]
    for i,line in enumerate(rows,1):
        line=line.split('//',1)[0].strip()
        if re.search(r'leg_odom_data2?\.(header\.frame_id|child_frame_id|pose(?:\.pose)?\s*=|pose\.pose\.(position\.x|orientation\.w))|leg_odom_trans(?:form)?\.(header\.frame_id|child_frame_id)|leg_odom_pub2_->publish|imu_msg.header.frame_id',line):
            picked.append(str(i)+' '+line[:145])
    print('厂商源码摘录，仅供核对')
    print('\n'.join(picked[:10]) or '未找到坐标系赋值')

def summarize(levels,frames,odoms,matched=False):
    if len(levels)>=10:
        p,q,r=np.percentile(levels,[10,50,90],axis=0)
        print('地面 %d 帧  高 %.2f cm  俯仰 %+.2f°  横滚 %+.2f°  %s'%(
              len(levels),*q,('变化较大，需复测' if np.any(r-p>1.) else '仅当前姿态')))
    else:
        print('有效地面帧不足',len(levels))
    print('里程计 父系 / 子系',dict(frames))
    if odoms:
        a=np.asarray(odoms,dtype=float)
        drift=np.linalg.norm(a[:,:2]-a[0,:2],axis=1).max()
        heading=np.max(np.abs((a[:,2]-a[0,2]+180)%360-180))
        print('位姿有效 %d 条，最大变化 %.2f 厘米 / %.2f°'%(len(a),100*drift,heading))
    if not frames:
        print('未收到 /leg_odom2，先查转发服务。')
    elif not matched and (len(frames)!=1 or not all(next(iter(frames)))):
        print('常规里程计坐标系不完整，需核对同源位姿。')
    if not odoms:
        print('尚无可用里程计位姿。')

def candidate(raw,k,r,settings,triangle=False,cone=False):
    """Preview only: this local planner has no connection to the ROS loop."""
    if r.forward_m is None or r.ground_plane is None:
        return '没有可定位的前方障碍'
    from local_detour import LocalDetour,Pose
    cal,front,radius=settings
    if cone:
        from cone_detour import ConeMission
        nav=ConeMission(cal,radius,front)
    elif triangle:
        from triangle_detour import TriangleMission
        nav=TriangleMission(cal,radius,front)
    else:
        nav=LocalDetour(cal,radius,front)
    nav.anchor=nav.last_pose=Pose(0.,0.,0.)
    nav.tried=set()
    nav.start_y=0.
    nav.front_y=r.forward_m
    nav.pass_to=r.forward_m+max(.75,radius+.25)
    nav.observe(raw,k,r.ground_plane,nav.anchor,0.,0.)
    nav.choose(0.,0.)
    if nav.phase!="LOOK_OUT":
        return "暂未选边 "+getattr(nav,"blocked_by",nav.reason)
    if triangle or cone:
        return "三角候选%s绕，首段 %.1f°，顶点横移 %.0f cm，预计回线纵距 %.0f cm"%(
            "右" if nav.side>0 else "左",nav.out_angle,abs(nav.lane)*100,
            100*(nav.plan[-1][1]+front))
    return "候选%s绕，首段 %.0f°，侧移目标 %.0f cm"%(
        "右" if nav.side>0 else "左",nav.out_angle,abs(nav.lane)*100)


def near_summary(points):
    """Describe returns in the stationary camera frame. Never filter a motion input."""
    if not points:
        return ()
    a=np.asarray(points,dtype=float)
    # Compare the nearest point in each exposure with every other exposure.
    # Nearest points on a broad surface can move; no repeat is not proof of noise.
    xy=a[:,:2]
    close=np.sum((xy[:,None,:]-xy[None,:,:])**2,axis=2)<=.04**2
    group=close[np.argmax(close.sum(axis=1))]
    mid=np.median(a[group],axis=0)
    print('近点复核  前方 %.1f cm  右侧 %+.1f cm  离地 %.1f cm  水平 4 cm 内重复 %d/%d 个命中帧'%(
          100*mid[0],100*mid[1],100*mid[2],group.sum(),len(points)))
    print('近点距离范围 %.1f 至 %.1f cm，所有命中均保留。'%(100*a[:,0].min(),100*a[:,0].max()))
    if group.sum()<3 or 2*group.sum()<len(points):
        return ()
    return tuple(sorted(np.flatnonzero(group),key=lambda i:np.linalg.norm(xy[i]-mid[:2])))


def main(boxes=False,triangle=False,cone=False):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data as qos
    from sensor_msgs.msg import Imu
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import PoseWithCovarianceStamped
    print('正在准备全分辨率静止检查。只读传感器，不发布速度，不改标定。')
    settings=config()
    engine=prepare()
    assessor=partial(engine,boxes=True) if boxes else engine
    if cone:
        print('单路锥静止定位，底座较长边暂按不超过 40 cm 预览，横移上限 85 cm。')
    elif boxes:
        print('落地箱体 V2，逐列核对低层、下两层、整列。保留所有障碍与连续空洞检查。')
    if triangle:
        print('三角绕行静止检查，斜出、斜回、回正。仅预览，不发布速度。')
    # This fallback can ONLY measure camera quality, never configure the controller.
    cal=settings[0] if settings else Calibration(.4168,-.04,0.,19.49,0.,.69,.44,.06)
    frames=Counter()
    pose_frames=Counter()
    imu_frames=Counter()
    pair=PoseMatch(("odom","base_link"))
    paired_poses=[]
    use_pair=False
    odoms=[]
    stats=Counter()
    depth=Counter()
    first={}
    ages=[]
    sync=Counter()
    history={name:deque(maxlen=180) for name in ('imu','odom','paired')}
    levels=[]
    snaps=[]
    cone_planes=[]
    times=[]
    diagnostic_example=[]
    observed=Counter()
    failures=Counter()
    hit_snaps={}
    points=[]
    streak=best=0
    def timing(raw,k,result,data):
        age,wait,work,done=data
        times.append((age,wait,work,time.monotonic()-done,
                      getattr(engine,'ground_ms',0.)/1000,getattr(engine,'pixel_ms',0.)/1000))
        if not diagnostic_example:
            diagnostic_example.append((raw,k,result))
    def problem(where,why):
        nonlocal streak
        if where=='depth':
            streak=0
        stats[where+'异常']+=1
        first.setdefault(where,str(why))
    rclpy.init(args=[])
    node=rclpy.create_node("lite3_static_check_only")
    stream=None
    try:
        clock=MotionTime(node.get_clock())
        def onmotion(topic,m):
            stats[topic]+=1
            if topic=='odom':
                frames[(m.header.frame_id,m.child_frame_id)]+=1
            elif topic=='pose':
                pose_frames[m.header.frame_id]+=1
            else:
                imu_frames[m.header.frame_id]+=1
            try:
                stamp=clock.convert(topic,stamp_ns(m.header))
                if topic in ('pose','odom'):
                    if topic=='odom' and m.header.frame_id and m.child_frame_id:
                        p=odometry_pose(m,0.)
                        odoms.append((p.right,p.forward,p.heading_deg))
                        history['odom'].append(stamp)
                    if topic=='pose' or not (m.header.frame_id and m.child_frame_id):
                        actual=pair.receive(int(topic=='odom'),m)
                        if actual is not None:
                            p=odometry_pose(actual,0.)
                            paired_poses.append((p.right,p.forward,p.heading_deg))
                            history['paired'].append(stamp-stamp_ns(m.header)+stamp_ns(actual.header))
                    return
                elif not all(math.isfinite(a) for a in (m.linear_acceleration.x,m.linear_acceleration.y,m.linear_acceleration.z)):
                    raise ValueError('IMU 数据无效')
                history[topic].append(stamp)
            except ValueError as err:
                problem(topic,err)
        node.create_subscription(Odometry,'/leg_odom2',partial(onmotion,'odom'),qos)
        node.create_subscription(PoseWithCovarianceStamped,'/leg_odom',partial(onmotion,'pose'),qos)
        node.create_subscription(Imu,'/imu/data',partial(onmotion,'imu'),qos)
        stream=CalibratedDepthStream(node,cal,partial(problem,'depth'),assess=assessor,diagnostic=timing)
        print('采集 6 秒，请保持静止。')
        until=time.monotonic()+6.
        last=0.
        while rclpy.ok() and time.monotonic()<until:
            rclpy.spin_once(node,timeout_sec=.01)
            item=stream.poll()
            if item is None:
                continue
            header,expires,raw,k,r=item
            now=time.monotonic()
            if now>=expires:
                problem('depth','处理超时')
                continue
            ts=stamp_ns(header)
            depth[r.coverage_problem or r.state]+=1
            if boxes:
                if r.layer_check is not None:
                    observed['frames']+=1
                    observed['old']+=int(all(t[1] for t in r.layer_check))
                    observed['new']+=int(all(t[2] for t in r.layer_check))
                    for cm,old,new,cols in r.layer_check:
                        if not new:
                            failures.update((cm,int(i)) for i in cols)
                if r.forward_m is not None:
                    observed['hits']+=1
                    points.append((r.forward_m,r.right_m,r.height_m))
                    if len(hit_snaps)<22:
                        hit_snaps[len(points)-1]=(raw,k)
                streak=streak+1 if not r.coverage_problem and r.state=='CLEAR' else 0
                best=max(best,streak)
            ages.append((node.get_clock().now().nanoseconds-ts)*1.e-6)
            for name,hist in history.items():
                if hist and min(abs(ts-val) for val in hist)<=150000000:
                    sync[name]+=1
            if now-last>.21 and len(snaps)<22:
                snaps.append((raw.copy(),k))
                if cone:
                    cone_planes.append(r.ground_plane)
                last=now
        rec=subscribers(node)
        writers={t:node.count_publishers(t) for t in ('/cmd_vel','/cmd_vel_corrected')}
        try:
            odom_sources={t:[v.node_namespace.rstrip('/')+'/'+v.node_name for v in node.get_publishers_info_by_topic(t)] for t in ('/leg_odom','/leg_odom2','/imu/data')}
        except (AttributeError,RuntimeError):
            odom_sources=['查询不可用']
        print('速度订阅',rec,'速度发布数',writers)
        print('来源',odom_sources)
        print('运动时钟',clock.domain,'接收',dict(stats))
        print('/leg_odom 父系',dict(pose_frames),'IMU 系',dict(imu_frames))
        if pair.count:
            print('两路位姿相同且相差不超 2 ms',pair.count)
        try:
            if len(frames)!=1:
                print('未找到唯一的里程计参考系和机体系')
            elif all(next(iter(frames))):
                check_bridge(node,next(iter(frames)))
                print('收到完整的里程计坐标系')
            else:
                expected, _ = check_bridge(node)
                if (list(pose_frames) == [expected[0]] and list(imu_frames) == [expected[1]]
                        and len(paired_poses)>=10 and not stats['pose异常'] and not stats['odom异常']):
                    use_pair=True
                    print('已确认同源位姿可用，巡航会持续核对两路里程计')
                else:
                    print('未证实同源位姿')
        except (OSError,ValueError,RuntimeError,AttributeError) as exc:
            print('核对厂商里程计时遇到问题',exc)
        if rec!=['/motion_sender'] or any(writers.values()):
            print('速度链路需要核实，请勿启动运动。')
    finally:
        if stream is not None:
            stream.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    for raw,k in snaps:
        level=measure(raw,k)
        if level is not None:
            levels.append(level)
    if use_pair:
        odoms=paired_poses
        sync['odom']=sync['paired']
    print('深度收到 %d 帧，内参配对 %d 组，送算 %d 帧，排队过期 %d 帧'%(
          stream.received,stream.matched,stream.submitted,stream.dropped_before_start))
    if times:
        v=np.asarray(times)*1000
        typical=np.median(v,axis=0)
        print('中位耗时 ms  到达 %.1f  等待 %.1f  计算 %.1f  取回 %.1f'%tuple(typical[:4]))
        if engine is not assess_3d:
            print('其中地面拟合 %.1f ms，逐像素检查 %.1f ms'%tuple(typical[4:]))
        print('完成时帧龄 p50 %.1f  p95 %.1f ms  超时线 350 ms'%tuple(np.percentile(v[:,:4].sum(axis=1),[50,95])))
    if diagnostic_example:
        raw,k,r=diagnostic_example[0]
        print('深度分辨率 %d x %d'%(k.width,k.height))
        if engine is not assess_3d:
            begin=time.monotonic()
            ref=assess_3d(raw,k,cal,boxes=boxes)
            elapsed=(time.monotonic()-begin)*1000.
            why=compare(ref,r)
            print('首帧离线对照，原算法 %.1f ms，%s'%(elapsed,'结果一致' if not why else '结果不同，暂停使用 '+why))
        if not ages:
            print('三维结果全部过期，未进行实时地面统计。')
    summarize(levels,frames,odoms,use_pair)
    print('深度有效期内 %d 帧，匹配 IMU %d、里程计 %d'%(len(ages),sync['imu'],sync['odom']))
    if ages:
        print('处理时帧龄中位数 %.0f ms，最大 %.0f ms'%(np.median(ages),max(ages)))
    print('通道统计'+('（当前配置）' if settings else '（仅预览假设）'),dict(depth))
    if boxes:
        print('同帧覆盖对比  共 %d 帧  V1 通过 %d  V2 通过 %d'%(
              observed['frames'],observed['old'],observed['new']))
        print('最终视觉判断  畅通 %d  发现障碍 %d（含待核） 最长连续畅通 %d 帧'%(
              depth['CLEAR'],observed['hits'],best))
        if failures:
            (cm,col),count=failures.most_common(1)[0]
            print('覆盖仍不足最常见位置  %d cm  从左第 %d 列  %d 帧'%(cm,col,count))
        pick=next((i for i in near_summary(points) if i in hit_snaps),None)
        if pick is not None:
            raw,k=hit_snaps[pick]
            r=assessor(raw,k,cal)
            print('静止快照  障碍 %.0f cm  '%(r.forward_m*100)+candidate(raw,k,r,settings or (cal,.274,.45),triangle,cone))
            print('候选只说明已观测几何，未验证转身净空，不作为运动许可。')
        elif points:
            print('最近点位置变化，暂不报告单帧绕行方向。须现场核对近物。')
        if cone:
            from cone_detour import static_summary
            static_summary(snaps,cone_planes,cal,settings is not None)
        if not settings:
            print('缺实测标定，仅比较画面，未启用底盘。')
    if first:
        print('最先出现的异常',first)
    print('只读检查结束。未验证实际行走方向、转身净空和制动。保持禁动。')

if __name__=="__main__":
    try:
        if sys.argv[1:] not in ([],['--boxes'],['--triangle'],['--cone']):
            raise SystemExit('仅支持只读检查、--boxes、--triangle 或 --cone 对照。')
        main(bool(sys.argv[1:]),sys.argv[1:] in (['--triangle'],['--cone']),sys.argv[1:]==['--cone'])
    except KeyboardInterrupt:
        print('只读检查取消。')
    except (ValueError,RuntimeError,ImportError,OSError) as exc:
        print('静止检查中断',exc)
        raise SystemExit(2)
