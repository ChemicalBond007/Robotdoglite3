"""Editable world objects. Rows are shared with the renderer and picking buffer."""
import numpy as np

VISIBLE, X, Y, Z, WIDTH, HEIGHT = range(6)
DOG, POST, STOOL = 1, 2, 3
DIALS = range(4,10)
CONES = range(10,12)
CABINETS = range(12,14)
TABLE = 14
BARS = range(15,19)
BINS = range(19,23)
STOOLS = (STOOL,23,24)
LIGHTS = range(25,28)
# Light rows share the renderer's six floating-point columns with the objects.
POWER, KELVIN = WIDTH, HEIGHT
NAMES = ("背景","机器狗","方柱／矮块","训练圆凳",*(f"样表 {i}" for i in range(1,7)),
         "锥桶 1","锥桶 2","巡检南柜","巡检北柜","抓取台",
         "红色长条 1","绿色长条 1","红色长条 2","绿色长条 2",
         *(f"放置箱 {c}" for c in "ABCD"),"高圆凳","矮圆凳",
         "灯光 1 · 主光","灯光 2 · 补光","灯光 3 · 后光")


def default_lights(contest):
    if contest:
        return np.array([(1,-2.05,-2.10,3.25,1.,4700),
                         (1, 2.10,-.25,3.15,.85,6000),
                         (1,-.60, 2.60,3.30,.95,5200)], np.float32)
    return np.array([(1,-1.05,-.50,2.38,1.,4700),
                     (1, 1.10,1.50,2.32,.70,6000),
                     (1,-.40,3.45,2.42,.80,5200)], np.float32)


def light_bounds(contest):
    if contest:
        return ((-4.25,4.25),(-4.75,4.75),(1.1,4.25))
    return ((-1.25,1.25),(-2.75,4.15),(1.1,2.45))


def from_layout(sc):
    rows = np.zeros((len(NAMES),6),np.float32)
    rows[DOG,VISIBLE]=1
    rows[POST]=(not sc.stool and sc.height>0,sc.lateral,sc.distance+sc.width/2,0,sc.width,sc.height or .32)
    rows[STOOL]=(sc.stool and sc.height>0,sc.lateral,sc.distance+(sc.width if sc.stool else .36)/2,
                 0,sc.width if sc.stool else .36,sc.height if sc.stool else .47)
    for i,key in enumerate(DIALS):
        single=sc.gauge_sample
        rows[key]=(sc.gauges and single in (0,i+1),0 if single else (i%3-1)*.34,
                   sc.gauge_distances[i]-.10,.50 if single else .63-.26*(i//3),.297,.210)
    for i,key in enumerate(CONES):
        rows[key]=(sc.contest,*sc.cones[2*i:2*i+2],0,.32,.67)
    for i,key in enumerate(CABINETS):
        rows[key]=(sc.contest,-1.,-1. if i==0 else 1.5,0,.5,.5)
    rows[TABLE]=(sc.contest,1.74,-1.,0,.8,.5)
    for i,key in enumerate(BARS):
        rows[key]=(sc.contest,1.48+.17*i,-1.19+.045*(i%2),.5,.1,.05)
    for i,key in enumerate(BINS):
        rows[key]=(sc.contest,.75+.5*i,2.75,0,.5,.5)
    rows[23]=(not sc.contest and not sc.single_obstacle,*sc.tall_stool_xy,0,.34,.65)
    rows[24]=(not sc.contest and not sc.single_obstacle,1.07,2.11,0,.54,.34)
    rows[LIGHTS]=default_lights(sc.contest)
    return rows


def objects(sc):
    return sc.objects if sc.objects is not None else from_layout(sc)


def visible_in(sc, ids):
    props=objects(sc)
    return any(props[k,VISIBLE] for k in ids)
