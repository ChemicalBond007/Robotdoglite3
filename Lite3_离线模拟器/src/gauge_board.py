"""Physical print layout and wall decals for the practice stand and competition field."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene_objects import BINS, CABINETS, DIALS, VISIBLE, X, Y, Z, objects

APP = Path(__file__).resolve().parents[1]
MATERIALS = APP / "赛事资料" if (APP/"赛事资料").is_dir() else APP.parent / "赛事资料"
PAPER_W, PAPER_H = .297, .210
TILE = (891,630)  # 3 texels per millimetre
STATIONS = {"出发区":(2.80,-2.24,-90), "巡检南柜正面":(-1.,-2.32,0),
            "巡检南柜背面":(-1.,.32,180), "巡检北柜正面":(-1.,.18,0),
            "巡检北柜背面":(-1.,2.82,180), "抓取台":(1.74,-2.06,0),
            "放置区":(1.50,1.62,0), "近凳起点":(2.15,-2.35,-90)}


@lru_cache(maxsize=12)
def paper_face(year, number):
    path = (MATERIALS/"2025四足大型组"/f"表盘{number}.png" if year==2025
            else MATERIALS/"2026表盘"/f"表盘{number}.jpg")
    with Image.open(path) as source:
        return source.convert("RGB")


@lru_cache(maxsize=4)
def board_texture(year, rotations):
    atlas = Image.new("RGB",(TILE[0]*3,TILE[1]*4),"white")
    for i,angle in enumerate(rotations):
        page = Image.new("RGB",TILE,"white")
        face = paper_face(year,i+1)
        if year==2026:
            # All six PDF pages use the same image matrix, in PostScript points.
            factor = 3*25.4/72
            size = (round(524.37*factor),round(446.15*factor))
            xy = (round(158.45*factor),round((595.32-56.047-446.15)*factor))
            pivot = (472,402)
        else:
            # Figure 5-1 is a composite with no per-dial print scale. Match the
            # measured 2026 outer rim for comparison; retain the 2025 artwork.
            size,xy,pivot = (480,480),((TILE[0]-480)//2,(TILE[1]-480)//2),None
        face = face.rotate(-angle,resample=Image.Resampling.BICUBIC,center=pivot,fillcolor="white")
        page.paste(face.resize(size,Image.Resampling.LANCZOS),xy)
        atlas.paste(page,(i%3*TILE[0],i//3*TILE[1]))
    # Arial 200 pt at three pixels per mm; use the native typographic height.
    font=ImageFont.truetype("arial.ttf",round(200*25.4/72*3))
    for i,ch in enumerate("ABCD",6):
        # Figure 6-5 shows a shorter letter strip above the A4 dial.
        strip = Image.new("RGB",(TILE[0],420),"white")
        draw = ImageDraw.Draw(strip)
        l,t,r,b = draw.textbbox((0,0),ch,font=font)
        draw.text(((strip.width-l-r)/2,(strip.height-t-b)/2),ch,fill="black",font=font)
        atlas.paste(strip.resize(TILE),(i%3*TILE[0],i//3*TILE[1]))
    return np.ascontiguousarray(atlas,dtype=np.uint8)


def plate_geometry(sc):
    rows, owners = [], []
    props=objects(sc)
    def add(key, row):
        rows.append(row)
        owners.append(key)
    for face in range(4):
        key=CABINETS[face//2]
        if props[key,VISIBLE]:
            x,y=props[key,[X,Y]]
            direction=1 if face%2==0 else -1
            y-=direction*.251
            add(key,(x,y,.255,direction,PAPER_W,PAPER_H,sc.contest_dials[face]))
            add(key,(x,y,.430,direction,PAPER_W,.140,6+sc.contest_letters[face]))
    for i,key in enumerate(BINS):
        if props[key,VISIBLE]:
            x,y=props[key,[X,Y]]
            add(key,(x,y-.252,.25,1,PAPER_W,.140,6+i))
    for i,key in enumerate(DIALS):
        if props[key,VISIBLE]:
            x,y,z=props[key,[X,Y,Z]]
            add(key,(x,y,z,1,PAPER_W,PAPER_H,i))
    return np.asarray(rows,np.float32).reshape((-1,7)),np.array(owners,np.uint8)


def plates(sc):
    return plate_geometry(sc)[0]
