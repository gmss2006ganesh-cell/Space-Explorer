"""
SHADOW STRIKE - Dodge & Destroy with your real body!
---------------------------------------------------------------------------
Full body gesture-controlled action game using MediaPipe Pose tracking.

HOW TO PLAY:
    - Move body LEFT/RIGHT to dodge incoming enemies
    - RAISE LEFT HAND  above shoulder -> fire LEFT LASER
    - RAISE RIGHT HAND above shoulder -> fire RIGHT LASER
    - DUCK fast -> activate SHIELD (destroys nearby enemies)
    - Destroy enemies for combo multipliers and power-ups!

INSTALL:
    python -m pip install opencv-python mediapipe numpy

RUN:
    python dodge_game.py

CONTROLS:
    SPACE = Start / Restart
    ESC   = Quit
"""

import os, time, math, random, traceback, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "pose_landmarker_full.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "pose_landmarker/pose_landmarker_full/float16/1/"
              "pose_landmarker_full.task")

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading pose model (~6MB, one-time)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done!")

# ── Colours ─────────────────────────────────────────────────────────────────
C = {
    "red":    (50, 50, 255), "green":  (50, 220, 80),
    "blue":   (255,100, 50), "yellow": (30, 220,220),
    "white":  (255,255,255), "black":  (0,   0,  0),
    "orange": (30, 165,255), "purple": (220, 60,220),
    "cyan":   (255,220,  0), "pink":   (180, 80,255),
    "gold":   (0,  200,255), "gray":   (120,120,120),
    "darkbg": (10,  12, 22),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ── Helpers ──────────────────────────────────────────────────────────────────
def txt(frame, text, pos, scale, color, bold=2):
    x,y = pos
    cv2.putText(frame, text, (x+2,y+2), FONT, scale, C["black"], bold+2, cv2.LINE_AA)
    cv2.putText(frame, text, (x,  y  ), FONT, scale, color,      bold,   cv2.LINE_AA)

def filled_rect_alpha(frame, x1,y1,x2,y2, color, alpha=0.5):
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    frame[y1:y2, x1:x2] = cv2.addWeighted(overlay, alpha, roi, 1-alpha, 0)

def glow_circle(frame, cx,cy, r, color, thickness=2):
    for i in range(3):
        faded = tuple(int(c*(0.3-i*0.08)) for c in color)
        cv2.circle(frame,(cx,cy),r+8+i*5,faded,thickness+1)
    cv2.circle(frame,(cx,cy),r,color,-1)
    cv2.circle(frame,(cx,cy),r,C["white"],2)

def lerp(a,b,t): return a + (b-a)*t

# ── Smoother ─────────────────────────────────────────────────────────────────
class Smoother:
    def __init__(self, a=0.28):
        self.a=a; self.x=self.y=None
    def update(self,x,y):
        if self.x is None: self.x,self.y=float(x),float(y)
        else: self.x=lerp(self.x,x,self.a); self.y=lerp(self.y,y,self.a)
        return int(self.x),int(self.y)

# ── Particle ─────────────────────────────────────────────────────────────────
class Particle:
    def __init__(self,x,y,color,speed=None,life=None,size=None,gravity=0.25):
        ang=random.uniform(0,2*math.pi)
        sp=speed or random.uniform(2,9)
        self.x,self.y=float(x),float(y)
        self.vx=math.cos(ang)*sp; self.vy=math.sin(ang)*sp
        self.life=life or random.randint(18,35)
        self.max_life=self.life
        self.color=color; self.r=size or random.randint(3,8)
        self.gravity=gravity
    def update(self):
        self.x+=self.vx; self.y+=self.vy
        self.vy+=self.gravity; self.life-=1
    def draw(self,frame):
        a=max(0,self.life/self.max_life)
        c=tuple(int(ch*a) for ch in self.color)
        cv2.circle(frame,(int(self.x),int(self.y)),max(1,int(self.r*a)),c,-1)

# ── Floating text pop ────────────────────────────────────────────────────────
class FloatText:
    def __init__(self,x,y,text,color,scale=0.9):
        self.x,self.y=float(x),float(y)
        self.text=text; self.color=color; self.scale=scale
        self.life=40; self.max_life=40
    def update(self): self.y-=1.2; self.life-=1
    def draw(self,frame):
        a=self.life/self.max_life
        c=tuple(int(ch*a) for ch in self.color)
        txt(frame,self.text,(int(self.x),int(self.y)),self.scale*a,c,1)

# ── Laser beam (player fires) ────────────────────────────────────────────────
class LaserBeam:
    def __init__(self,x,y,W):
        self.x=float(x); self.y=float(y)
        self.life=8; self.W=W
    def update(self): self.life-=1
    def alive(self): return self.life>0
    def draw(self,frame):
        a=self.life/8
        thick=max(1,int(5*a))
        cv2.line(frame,(int(self.x),int(self.y)),(self.W,int(self.y)),
                 tuple(int(c*a) for c in C["cyan"]),thick)
        cv2.line(frame,(int(self.x),int(self.y)),(self.W,int(self.y)),
                 tuple(int(c*a*0.4) for c in C["white"]),1)

# ── Power-up ──────────────────────────────────────────────────────────────────
POWERUPS = [
    {"name":"SHIELD+",  "color":C["cyan"],   "effect":"shield"},
    {"name":"SLOW-MO",  "color":C["purple"], "effect":"slow"},
    {"name":"+1 LIFE",  "color":C["red"],    "effect":"life"},
    {"name":"NUKE!",    "color":C["gold"],   "effect":"nuke"},
    {"name":"RAPID",    "color":C["green"],  "effect":"rapid"},
]

class PowerUp:
    def __init__(self,x,y,W,H):
        self.info=random.choice(POWERUPS)
        self.x=float(x); self.y=float(y)
        self.vy=random.uniform(-2,2)
        self.alive=True; self.timer=0
        self.W=W; self.H=H
    def update(self):
        self.x-=3; self.y+=self.vy
        self.y=max(80,min(self.H-40,self.y))
        self.timer+=1
        if self.x<-40 or self.timer>300: self.alive=False
    def draw(self,frame,fc):
        if not self.alive: return
        cx,cy=int(self.x),int(self.y)
        pulse=int(8*abs(math.sin(fc*0.1)))
        cv2.circle(frame,(cx,cy),22+pulse,self.info["color"],2)
        cv2.circle(frame,(cx,cy),18,
                   tuple(int(c*0.35) for c in self.info["color"]),-1)
        n=self.info["name"]
        scale=0.38 if len(n)>6 else 0.42
        tw=cv2.getTextSize(n,FONT,scale,1)[0][0]
        txt(frame,n,(cx-tw//2,cy+5),scale,C["white"],1)
    def hits(self,px,py):
        return math.hypot(self.x-px,self.y-py)<36

# ── Enemy ─────────────────────────────────────────────────────────────────────
ETYPES=[
    {"name":"BULLET",  "color":C["red"],    "r":14, "sm":1.0,  "pts":10, "hp":1,"shape":"circle"},
    {"name":"BOMB",    "color":C["orange"], "r":26, "sm":0.65, "pts":25, "hp":2,"shape":"circle"},
    {"name":"LASER",   "color":C["cyan"],   "r":10, "sm":1.5,  "pts":15, "hp":1,"shape":"laser"},
    {"name":"DRONE",   "color":C["purple"], "r":20, "sm":0.85, "pts":30, "hp":3,"shape":"diamond"},
    {"name":"MISSILE", "color":C["pink"],   "r":16, "sm":1.1,  "pts":20, "hp":2,"shape":"rect"},
    {"name":"BOSS",    "color":C["gold"],   "r":40, "sm":0.55, "pts":150,"hp":15,"shape":"boss"},
]

class Enemy:
    def __init__(self,W,H,speed,etype=None):
        self.et=etype or random.choice(ETYPES[:5])  # no boss from random
        self.x=float(W+50)
        self.y=float(random.randint(90,H-60))
        self.speed=speed*self.et["sm"]*random.uniform(0.9,1.1)
        self.r=self.et["r"]; self.color=self.et["color"]
        self.pts=self.et["pts"]; self.shape=self.et["shape"]
        self.hp=self.et["hp"]; self.max_hp=self.et["hp"]
        self.alive=True; self.hit_flash=0
        self.angle=0.0
        # Drone homes in slightly
        self.home=(self.shape=="diamond" or self.shape=="boss")
        self.W=W; self.H=H

    def update(self,px,py,slow):
        spd=self.speed*(0.4 if slow else 1.0)
        if self.home:
            dx=px-self.x; dy=py-self.y
            dist=math.hypot(dx,dy) or 1
            self.x+=dx/dist*spd*0.4
            self.y+=dy/dist*spd*0.4
        else:
            self.x-=spd
        self.angle+=3
        if self.hit_flash>0: self.hit_flash-=1

    def off_screen(self): return self.x < -80

    def hits_player(self,px,py,pr):
        return math.hypot(self.x-px,self.y-py)<(self.r+pr)

    def hits_laser(self,lx,ly):
        return abs(self.y-ly)<(self.r+8) and self.x>lx-10

    def take_hit(self):
        self.hp-=1; self.hit_flash=8
        if self.hp<=0: self.alive=False
        return self.hp<=0

    def draw(self,frame):
        cx,cy=int(self.x),int(self.y)
        col=C["white"] if self.hit_flash>0 else self.color

        if self.shape=="circle":
            glow_circle(frame,cx,cy,self.r,col)
        elif self.shape=="laser":
            cv2.line(frame,(cx,cy-5),(cx+50,cy),col,8)
            cv2.line(frame,(cx,cy+5),(cx+50,cy),col,8)
            cv2.line(frame,(cx,cy),(cx+50,cy),C["white"],2)
        elif self.shape=="rect":
            cv2.rectangle(frame,(cx-28,cy-self.r//2),(cx+10,cy+self.r//2),col,-1)
            cv2.rectangle(frame,(cx-28,cy-self.r//2),(cx+10,cy+self.r//2),C["white"],2)
            # Flame trail
            for i in range(5):
                fx=cx+10+i*7; fy=cy+random.randint(-5,5)
                cv2.circle(frame,(fx,fy),4,C["orange"],-1)
        elif self.shape=="diamond":
            ang=math.radians(self.angle)
            pts=[]
            for i in range(4):
                a=ang+i*math.pi/2
                pts.append([cx+int(self.r*math.cos(a)),
                             cy+int(self.r*math.sin(a))])
            cv2.fillPoly(frame,[np.array(pts)],col)
            cv2.polylines(frame,[np.array(pts)],True,C["white"],2)
        elif self.shape=="boss":
            # Big pulsing boss
            pulse=int(6*abs(math.sin(self.angle*0.05)))
            for i in range(3):
                cv2.circle(frame,(cx,cy),self.r+20+i*8+pulse,
                           tuple(int(c*0.2) for c in col),2)
            cv2.circle(frame,(cx,cy),self.r,col,-1)
            cv2.circle(frame,(cx,cy),self.r,C["white"],3)
            cv2.circle(frame,(cx,cy),self.r//2,C["white"],-1)
            # HP bar
            bw=80
            hp_frac=self.hp/self.max_hp
            cv2.rectangle(frame,(cx-bw//2,cy-self.r-18),
                          (cx+bw//2,cy-self.r-8),(60,0,0),-1)
            cv2.rectangle(frame,(cx-bw//2,cy-self.r-18),
                          (cx-bw//2+int(bw*hp_frac),cy-self.r-8),C["red"],-1)
            txt(frame,"BOSS",(cx-20,cy-self.r-22),0.55,C["gold"])

# ── HUD ───────────────────────────────────────────────────────────────────────
def draw_hud(frame,score,lives,max_lives,hs,level,shield,combo,
             slow_timer,rapid_timer,W,H):
    # Top bar
    filled_rect_alpha(frame,0,0,W,72,C["darkbg"],0.85)
    cv2.rectangle(frame,(0,72),(W,75),(60,60,140),-1)

    txt(frame,f"SCORE  {score:07d}",(16,46),0.9,C["yellow"])
    txt(frame,f"BEST {hs:07d}",(270,46),0.7,C["gray"])

    # Level badge
    filled_rect_alpha(frame,W//2-60,6,W//2+60,62,(30,10,80),0.7)
    txt(frame,f"LEVEL {level}",(W//2-50,48),1.0,C["cyan"])

    # Combo
    if combo>1:
        col=C["gold"] if combo>=5 else C["orange"]
        txt(frame,f"x{combo} COMBO",(W//2-70,H-12),1.1,col,3)

    # Lives (hearts)
    for i in range(max_lives):
        hx=W-180+i*52; hy=14
        col=C["red"] if i<lives else (50,50,50)
        cv2.circle(frame,(hx,hy),11,col,-1)
        cv2.circle(frame,(hx+16,hy),11,col,-1)
        pts=np.array([[hx-11,hy+6],[hx+27,hy+6],[hx+8,hy+28]])
        cv2.fillPoly(frame,[pts],col)

    # Shield bar
    bx,by,bw,bh=12,78,200,14
    cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),(40,40,40),-1)
    sw=int(bw*min(1,shield))
    if sw>0:
        sg=cv2.addWeighted(
            np.full((bh,sw,3),C["cyan"],dtype=np.uint8),0.9,
            frame[by:by+bh,bx:bx+sw],0.1,0)
        frame[by:by+bh,bx:bx+sw]=sg
    cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),C["white"],1)
    txt(frame,"SHIELD",(bx+bw+8,by+12),0.45,C["cyan"],1)

    # Power-up timers
    ty=78
    if slow_timer>0:
        frac=slow_timer/300
        bx2=230
        cv2.rectangle(frame,(bx2,ty),(bx2+120,ty+14),(40,40,40),-1)
        cv2.rectangle(frame,(bx2,ty),(bx2+int(120*frac),ty+14),C["purple"],-1)
        txt(frame,"SLOW-MO",(bx2+125,ty+12),0.42,C["purple"],1)
    if rapid_timer>0:
        frac=rapid_timer/200
        bx3=230 if slow_timer==0 else 420
        cv2.rectangle(frame,(bx3,ty),(bx3+120,ty+14),(40,40,40),-1)
        cv2.rectangle(frame,(bx3,ty),(bx3+int(120*frac),ty+14),C["green"],-1)
        txt(frame,"RAPID",(bx3+125,ty+12),0.42,C["green"],1)

# ── Screens ───────────────────────────────────────────────────────────────────
def draw_start(frame,hs,W,H,fc):
    filled_rect_alpha(frame,0,0,W,H,C["darkbg"],0.82)

    # Animated title
    shake=int(3*math.sin(fc*0.15))
    txt(frame,"SHADOW STRIKE",(W//2-280+shake,H//2-140),2.0,C["red"],5)
    txt(frame,"SHADOW STRIKE",(W//2-280,H//2-140),2.0,C["gold"],3)

    lines=[
        ("Move body LEFT / RIGHT  →  Dodge",       C["white"],   0.75),
        ("Raise LEFT hand   →  Fire LEFT laser",   C["cyan"],    0.72),
        ("Raise RIGHT hand  →  Fire RIGHT laser",  C["cyan"],    0.72),
        ("DUCK fast         →  SHIELD burst",      C["purple"],  0.72),
        ("Collect power-ups for SLOW-MO / NUKE!",  C["gold"],    0.70),
    ]
    for i,(line,col,sc) in enumerate(lines):
        tw=cv2.getTextSize(line,FONT,sc,2)[0][0]
        txt(frame,line,(W//2-tw//2, H//2-50+i*38),sc,col)

    txt(frame,f"Best Score: {hs}",(W//2-100,H//2+160),0.85,C["yellow"])

    pulse=abs(math.sin(fc*0.08))
    col=tuple(int(lerp(200,255,pulse)) for _ in range(3))
    tw=cv2.getTextSize("PRESS SPACE TO START",FONT,1.1,3)[0][0]
    txt(frame,"PRESS SPACE TO START",(W//2-tw//2,H//2+220),1.1,col,3)

def draw_gameover(frame,score,hs,level,W,H,fc):
    filled_rect_alpha(frame,0,0,W,H,C["darkbg"],0.85)

    txt(frame,"YOU FELL",(W//2-185,H//2-130),2.2,C["red"],5)

    filled_rect_alpha(frame,W//2-220,H//2-80,W//2+220,H//2+80,(30,10,50),0.8)
    txt(frame,f"{score:,}",(W//2-cv2.getTextSize(f"{score:,}",FONT,1.8,3)[0][0]//2,
                             H//2-10),1.8,C["gold"],3)
    txt(frame,"SCORE",(W//2-35,H//2+35),0.7,C["gray"])
    txt(frame,f"Level Reached: {level}",(W//2-120,H//2+70),0.75,C["cyan"])

    if score>=hs and score>0:
        pulse=abs(math.sin(fc*0.12))
        col=tuple(int(lerp(150,255,pulse)) for _ in range(3))
        txt(frame,"★  NEW HIGH SCORE  ★",
            (W//2-cv2.getTextSize("★  NEW HIGH SCORE  ★",FONT,1.0,2)[0][0]//2,
             H//2+115),1.0,col,2)
    else:
        txt(frame,f"Best: {hs:,}",
            (W//2-cv2.getTextSize(f"Best: {hs:,}",FONT,0.8,2)[0][0]//2,
             H//2+115),0.8,C["white"])

    pulse=abs(math.sin(fc*0.09))
    col=tuple(int(lerp(180,255,pulse)) for _ in range(3))
    tw=cv2.getTextSize("PRESS SPACE TO RETRY",FONT,1.0,2)[0][0]
    txt(frame,"PRESS SPACE TO RETRY",(W//2-tw//2,H//2+175),1.0,col,2)

# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    ensure_model()

    base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options=mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker=mp_vision.PoseLandmarker.create_from_options(options)

    cap=cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    ret,frame=cap.read()
    if not ret: print("Webcam error"); return
    H,W=frame.shape[:2]
    print(f"Resolution: {W}x{H}")

    smoother=Smoother(0.28)

    # ── State ──
    ST_START=0; ST_PLAY=1; ST_OVER=2
    state=ST_START

    def reset():
        return dict(
            score=0, lives=3, max_lives=3, level=1,
            enemies=[], powerups=[], particles=[], floats=[], lasers=[],
            spawn_t=0, spawn_int=55, espeed=5.5,
            inv_t=0, shield=1.0, combo=0, combo_t=0,
            slow_t=0, rapid_t=0,
            base_sy=None, duck_cd=0,
            boss_spawned=False,
            laser_cd=0,
        )

    g=reset()
    hs=0; fc=0
    ts_start=time.time(); last_ts=-1

    while True:
        try:
            ret,raw=cap.read()
            if not ret: time.sleep(0.05); continue
            frame=cv2.flip(raw,1)
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            mpi=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            ts=int((time.time()-ts_start)*1000)
            if ts<=last_ts: ts=last_ts+1
            last_ts=ts
            result=landmarker.detect_for_video(mpi,ts)
            fc+=1

            # ── Pose extraction ──────────────────────────────────────────────
            px,py=W//2,H//2
            lw_up=rw_up=False
            ducking=False
            pose_ok=False

            if result.pose_landmarks:
                lm=result.pose_landmarks[0]
                # Draw skeleton
                BONES=[(11,12),(11,13),(13,15),(12,14),(14,16),
                        (11,23),(12,24),(23,24),(23,25),(24,26),
                        (25,27),(26,28),(0,11),(0,12)]
                for a,b in BONES:
                    ax=int(lm[a].x*W); ay=int(lm[a].y*H)
                    bx=int(lm[b].x*W); by=int(lm[b].y*H)
                    cv2.line(frame,(ax,ay),(bx,by),(0,160,80),2)
                for l in lm:
                    cv2.circle(frame,(int(l.x*W),int(l.y*H)),4,(0,255,100),-1)

                lsx=lm[11].x*W; lsy=lm[11].y*H
                rsx=lm[12].x*W; rsy=lm[12].y*H
                raw_x=(lsx+rsx)/2; raw_y=(lsy+rsy)/2
                px,py=smoother.update(raw_x,raw_y)
                pose_ok=True

                # Wrist above shoulder = hand raised = laser
                lw_up=lm[15].y < lm[11].y - 0.05   # left wrist above left shoulder
                rw_up=lm[16].y < lm[12].y - 0.05   # right wrist above right shoulder

                # Duck detection
                if state==ST_PLAY:
                    if g["base_sy"] is None: g["base_sy"]=raw_y
                    else: g["base_sy"]=g["base_sy"]*0.98+raw_y*0.02
                    if raw_y > g["base_sy"] + 0.10*H and g["duck_cd"]==0:
                        ducking=True

            # ── Darken feed ──────────────────────────────────────────────────
            frame=(frame*0.5).astype(np.uint8)

            # ════════════════════════════════════════════════════════════════
            if state==ST_START:
                draw_start(frame,hs,W,H,fc)

            # ════════════════════════════════════════════════════════════════
            elif state==ST_PLAY:

                # Timers
                if g["inv_t"]>0:   g["inv_t"]-=1
                if g["combo_t"]>0: g["combo_t"]-=1
                else:              g["combo"]=0
                if g["slow_t"]>0:  g["slow_t"]-=1
                if g["rapid_t"]>0: g["rapid_t"]-=1
                if g["duck_cd"]>0: g["duck_cd"]-=1
                if g["laser_cd"]>0: g["laser_cd"]-=1

                slow=g["slow_t"]>0
                rapid=g["rapid_t"]>0

                # Level scaling
                new_lv=max(1,g["score"]//300+1)
                if new_lv>g["level"]:
                    g["level"]=new_lv
                    g["espeed"]=5.5+(g["level"]-1)*0.9
                    g["spawn_int"]=max(15,55-(g["level"]-1)*6)
                    # Give shield back on level up
                    g["shield"]=min(1.0,g["shield"]+0.3)
                    g["floats"].append(FloatText(W//2-80,H//2,
                        f"LEVEL {g['level']}!",C["cyan"],1.2))

                # Boss every 5 levels
                boss_lv=g["level"]%5==0 and g["level"]>0
                if boss_lv and not g["boss_spawned"]:
                    g["enemies"].append(Enemy(W,H,g["espeed"],ETYPES[5]))
                    g["boss_spawned"]=True
                    g["floats"].append(FloatText(W//2-100,H//2-60,
                        "BOSS INCOMING!",C["red"],1.4))
                if not boss_lv: g["boss_spawned"]=False

                # Spawn enemies
                g["spawn_t"]+=1
                if g["spawn_t"]>=g["spawn_int"]:
                    g["spawn_t"]=0
                    g["enemies"].append(Enemy(W,H,g["espeed"]))
                    if g["level"]>=3 and random.random()<0.35:
                        g["enemies"].append(Enemy(W,H,g["espeed"]))

                # Spawn power-ups
                if random.random()<0.004:
                    pu_x=W+30
                    pu_y=random.randint(90,H-60)
                    g["powerups"].append(PowerUp(pu_x,pu_y,W,H))

                # Player fires lasers
                laser_rate=8 if rapid else 22
                if (lw_up or rw_up) and g["laser_cd"]==0:
                    g["laser_cd"]=laser_rate
                    if lw_up:
                        g["lasers"].append(LaserBeam(px,int(lm[15].y*H) if pose_ok else py,W))
                    if rw_up:
                        g["lasers"].append(LaserBeam(px,int(lm[16].y*H) if pose_ok else py,W))

                # Update lasers
                for lb in g["lasers"]: lb.update()
                # Laser-enemy collision
                for lb in g["lasers"][:]:
                    for en in g["enemies"][:]:
                        if en.alive and lb.alive() and en.hits_laser(lb.x,lb.y):
                            killed=en.take_hit()
                            for _ in range(12):
                                g["particles"].append(Particle(en.x,en.y,en.color))
                            if killed:
                                pts=en.pts*(1+g["combo"]//3)
                                g["score"]+=pts
                                g["combo"]+=1; g["combo_t"]=90
                                g["floats"].append(
                                    FloatText(en.x,en.y,f"+{pts}",C["gold"]))
                g["lasers"]=[lb for lb in g["lasers"] if lb.alive()]

                # Duck → shield burst
                if ducking and g["duck_cd"]==0:
                    g["duck_cd"]=45
                    g["shield"]=min(1.0,g["shield"]+0.5)
                    # Shockwave destroy nearby enemies
                    for en in g["enemies"][:]:
                        if math.hypot(en.x-px,en.y-py)<180:
                            en.alive=False
                            for _ in range(15):
                                g["particles"].append(Particle(en.x,en.y,C["cyan"]))
                            g["score"]+=en.pts; g["combo"]+=1; g["combo_t"]=90
                    g["floats"].append(FloatText(px-50,py-60,"SHIELD BURST!",C["cyan"],0.9))

                # Shield drain/regen
                if g["shield"]>0: g["shield"]=max(0,g["shield"]-0.001)
                g["shield"]=min(1.0,g["shield"]+0.003)

                # Update enemies
                for en in g["enemies"]:
                    en.update(px,py,slow)

                # Enemy-player collision
                if g["inv_t"]==0:
                    for en in g["enemies"][:]:
                        if en.alive and en.hits_player(px,py,26):
                            g["lives"]-=1
                            g["inv_t"]=100
                            g["combo"]=0
                            for _ in range(35):
                                g["particles"].append(Particle(px,py,C["red"]))
                            g["floats"].append(FloatText(px-30,py-50,"HIT!",C["red"],1.1))
                            en.alive=False
                            if g["lives"]<=0:
                                if g["score"]>hs: hs=g["score"]
                                state=ST_OVER
                            break

                # Power-up collection
                for pu in g["powerups"][:]:
                    pu.update()
                    if pu.hits(px,py):
                        eff=pu.info["effect"]
                        if eff=="shield":   g["shield"]=min(1.0,g["shield"]+0.6)
                        elif eff=="slow":   g["slow_t"]=300
                        elif eff=="life":
                            g["lives"]=min(g["max_lives"],g["lives"]+1)
                        elif eff=="nuke":
                            for en in g["enemies"]:
                                en.alive=False
                                for _ in range(10):
                                    g["particles"].append(Particle(en.x,en.y,C["gold"]))
                            g["score"]+=500
                            g["floats"].append(FloatText(W//2-60,H//2-40,
                                "NUKE!",C["gold"],1.5))
                        elif eff=="rapid":  g["rapid_t"]=200
                        g["floats"].append(
                            FloatText(px-40,py-60,pu.info["name"],pu.info["color"],0.85))
                        pu.alive=False

                g["enemies"]=[e for e in g["enemies"] if e.alive and not e.off_screen()]
                g["powerups"]=[pu for pu in g["powerups"] if pu.alive]

                # Score for dodging
                for en in [e for e in g["enemies"] if e.off_screen()]:
                    g["score"]+=3

                # ── Draw ─────────────────────────────────────────────────────
                # Background grid
                for gx in range(0,W,80):
                    cv2.line(frame,(gx,0),(gx,H),(20,20,40),1)
                for gy in range(0,H,60):
                    cv2.line(frame,(0,gy),(W,gy),(20,20,40),1)

                # Lasers
                for lb in g["lasers"]: lb.draw(frame)

                # Power-ups
                for pu in g["powerups"]: pu.draw(frame,fc)

                # Enemies
                for en in g["enemies"]: en.draw(frame)

                # Particles
                for p in g["particles"]: p.update(); p.draw(frame)
                g["particles"]=[p for p in g["particles"] if p.life>0]

                # Float texts
                for ft in g["floats"]: ft.update(); ft.draw(frame)
                g["floats"]=[ft for ft in g["floats"] if ft.life>0]

                # Player
                inv_flash=g["inv_t"]>0 and fc%6<3
                if not inv_flash:
                    # Shield aura
                    if g["shield"]>0.3:
                        pulse=int(8*abs(math.sin(fc*0.12)))
                        cv2.circle(frame,(px,py),42+pulse,C["cyan"],2)
                    glow_circle(frame,px,py,26,C["green"])
                    # Raised hand indicators
                    if pose_ok:
                        if lw_up:
                            cv2.line(frame,(px,py),(int(lm[15].x*W),int(lm[15].y*H)),
                                     C["cyan"],3)
                        if rw_up:
                            cv2.line(frame,(px,py),(int(lm[16].x*W),int(lm[16].y*H)),
                                     C["cyan"],3)

                # No pose warning
                if not pose_ok:
                    txt(frame,"⚠ Step into frame — full body needed",
                        (W//2-260,H-16),0.8,C["red"])

                draw_hud(frame,g["score"],g["lives"],g["max_lives"],hs,g["level"],
                         g["shield"],g["combo"],g["slow_t"],g["rapid_t"],W,H)
                txt(frame,"↑L/R hand=LASER | Duck=SHIELD | Dodge all enemies",
                    (W//2-330,H-10),0.6,C["gray"],1)

            # ════════════════════════════════════════════════════════════════
            elif state==ST_OVER:
                draw_gameover(frame,g["score"],hs,g["level"],W,H,fc)

            # ── Show ─────────────────────────────────────────────────────────
            cv2.imshow("Shadow Strike",frame)
            k=cv2.waitKey(1)&0xFF
            if k==27: break
            elif k==32:
                if state==ST_START: state=ST_PLAY; g=reset()
                elif state==ST_OVER: state=ST_PLAY; g=reset()

        except Exception:
            print("\n[ERROR]"); traceback.print_exc(); time.sleep(0.1)

    cap.release(); cv2.destroyAllWindows(); landmarker.close()

if __name__=="__main__":
    try: main()
    except Exception: traceback.print_exc()
    finally: print("\nPress Enter to close..."); input()