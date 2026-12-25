"""
Iron Man Holographic Suit Explorer — Natural Tony Stark Style
- TWO HANDS: grab, rotate, zoom, flick — just like the movies
- Parts float with real physics, smooth momentum
- Pinch with ONE hand = grab & move a part
- TWO hand pinch around a part = ROTATE it (spin with fingers)
- Spread two pinches apart = ZOOM IN (like a phone pinch zoom)
- Flick wrist fast = send part flying
- Open palm facing part = gentle PUSH (force field)
- All parts glow blue glass with inner details that rotate
"""

import cv2
import numpy as np
import math, time, random
from cvzone.HandTrackingModule import HandDetector

# ────────────────────────────────────────────────────────────────
# Suit part definitions — name, landmark ids, color, sub-components
# ────────────────────────────────────────────────────────────────
PART_DEFS = [
    {"name":"REPULSOR",     "lm":[3,4],          "color":(255,200,60),
     "detail":["OUTPUT: 3.2 GW","BEAM WIDTH: 4°","FREQ: 18 THz","STATUS: ARMED"]},
    {"name":"INDEX GUARD",  "lm":[5,6,7,8],      "color":(100,160,255),
     "detail":["MAT: TITANIUM","THICK: 4mm","JOINT: SERVO x2","LOAD: 12 kN"]},
    {"name":"VIBRANIUM PLATE","lm":[9,10,11,12], "color":(180,80,255),
     "detail":["CORE: VIBRANIUM","ABSORB: 94%","TEMP: 210°C","PWR: 98%"]},
    {"name":"RING SHIELD",  "lm":[13,14,15,16],  "color":(60,220,180),
     "detail":["TYPE: ENERGY","RADIUS: 0.8m","CHARGE: 87%","REGEN: ON"]},
    {"name":"PINKY BLADE",  "lm":[17,18,19,20],  "color":(255,80,140),
     "detail":["EDGE: ACTIVE","LENGTH: 9cm","FREQ: 40kHz","CUT FORCE: 8kN"]},
    {"name":"THUMB JOINT",  "lm":[1,2,3],        "color":(80,220,255),
     "detail":["SERVO: x3","TORQUE: 180Nm","RANGE: 270°","STATUS: OK"]},
    {"name":"PALM CORE",    "lm":[0,5,9,13,17],  "color":(120,200,255),
     "detail":["ARC REACTOR","OUTPUT: 8 GW","TEMP: 290°C","UPTIME: 99.9%"]},
]

CONNECTIONS = [
    (0,1),(0,5),(0,17),(5,9),(9,13),(13,17),
    (1,2),(2,3),(3,4),(5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),(13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),
]

def dist2(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def lerp(a, b, t):
    return a + (b-a)*t

# ────────────────────────────────────────────────────────────────
# Floating holographic part
# ────────────────────────────────────────────────────────────────
class HoloPart:
    def __init__(self, defn):
        self.name    = defn["name"]
        self.lm_ids  = defn["lm"]
        self.color   = defn["color"]
        self.detail  = defn["detail"]

        # State
        self.attached   = True
        self.x = self.y = 0.0
        self.vx = self.vy = 0.0
        self.angle      = 0.0          # rotation (degrees)
        self.spin       = 0.0          # angular velocity
        self.scale      = 1.0          # zoom
        self.target_scale = 1.0
        self.radius     = 48           # display size
        self.grabbed    = False        # being held by pinch
        self.grab_offset= (0,0)
        self.inspect    = False        # full inspection mode
        self.alpha_pulse= random.uniform(0, math.pi*2)
        self.origin_pts = []           # last seen attached positions

    # ── attach / detach ───────────────────────────────────────
    def detach(self, pts, fling_vx=0, fling_vy=0):
        if not self.attached: return
        self.attached = False
        valid = [i for i in self.lm_ids if i < len(pts)]
        if valid:
            self.x = sum(pts[i][0] for i in valid)/len(valid)
            self.y = sum(pts[i][1] for i in valid)/len(valid)
        self.vx = fling_vx + random.uniform(-1,1)
        self.vy = fling_vy + random.uniform(-2,0)
        self.spin = random.uniform(-3, 3)
        self.grabbed = False

    def reattach(self):
        self.attached = True
        self.grabbed  = False
        self.inspect  = False
        self.vx = self.vy = 0
        self.spin = 0
        self.scale = 1.0
        self.target_scale = 1.0
        self.angle = 0

    # ── physics update ────────────────────────────────────────
    def update(self, W, H):
        if self.attached: return
        if not self.grabbed:
            self.x  += self.vx
            self.y  += self.vy
            self.vy += 0.12        # gravity
            self.vx *= 0.985
            self.vy *= 0.985
            self.angle += self.spin
            self.spin  *= 0.97
            # bounce
            r = self.radius * self.scale
            if self.x < r:       self.x=r;       self.vx=abs(self.vx)*0.6
            if self.x > W-r:     self.x=W-r;     self.vx=-abs(self.vx)*0.6
            if self.y < r+60:    self.y=r+60;    self.vy=abs(self.vy)*0.5
            if self.y > H-r-40:  self.y=H-r-40;  self.vy=-abs(self.vy)*0.55; self.vx*=0.88

        self.scale = lerp(self.scale, self.target_scale, 0.08)

    # ── draw when floating ────────────────────────────────────
    def draw(self, canvas):
        if self.attached: return
        cx, cy = int(self.x), int(self.y)
        s  = self.scale
        r  = int(self.radius * s)
        t  = time.time()
        pk = 0.65 + 0.35*math.sin(t*2.5 + self.alpha_pulse)
        flk= random.uniform(0.90, 1.0)
        c  = tuple(int(ch*pk*flk) for ch in self.color)
        bc = tuple(min(255,int(ch*1.4)) for ch in self.color)

        if self.inspect and s > 1.8:
            self._draw_inspect(canvas, cx, cy, r, c, bc, t)
        else:
            self._draw_orb(canvas, cx, cy, r, c, bc, t)

    def _draw_orb(self, canvas, cx, cy, r, c, bc, t):
        """Rotating holographic orb with inner wireframe"""
        # Outer glow rings
        for rr, a in [(r+20,0.06),(r+12,0.10),(r+5,0.16)]:
            ov = canvas.copy()
            cv2.circle(ov,(cx,cy),rr,c,1)
            cv2.addWeighted(ov,a,canvas,1-a,0,canvas)

        # Glass sphere fill
        ov = canvas.copy()
        cv2.circle(ov,(cx,cy),r,tuple(ch//6 for ch in c),-1)
        cv2.addWeighted(ov,0.5,canvas,0.5,0,canvas)
        cv2.circle(canvas,(cx,cy),r,c,2)

        # Inner rotating 3-D wireframe skeleton
        sides = max(3, len(self.lm_ids))
        for i in range(sides):
            a1 = math.radians(self.angle + i*360/sides)
            a2 = math.radians(self.angle + (i+1)*360/sides)
            # equatorial ring
            x1=cx+int(r*0.75*math.cos(a1)); y1=cy+int(r*0.30*math.sin(a1))
            x2=cx+int(r*0.75*math.cos(a2)); y2=cy+int(r*0.30*math.sin(a2))
            cv2.line(canvas,(x1,y1),(x2,y2),c,1)
            # pole lines
            top_y = cy - int(r*0.7)
            bot_y = cy + int(r*0.7)
            cv2.line(canvas,(x1,y1),(cx,top_y),tuple(ch//2 for ch in c),1)
            cv2.line(canvas,(x1,y1),(cx,bot_y),tuple(ch//2 for ch in c),1)
            # node dots
            cv2.circle(canvas,(x1,y1),3,bc,-1)

        # Center glow dot
        cv2.circle(canvas,(cx,cy),r//4,bc,-1)
        cv2.circle(canvas,(cx,cy),r//4+4,c,1)

        # Name label
        lbl_col = (255,255,255) if self.grabbed else bc
        cv2.putText(canvas, self.name,
                    (cx - len(self.name)*5, cy - r - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, lbl_col, 1, cv2.LINE_AA)

        # Grab ring
        if self.grabbed:
            cv2.circle(canvas,(cx,cy),r+6,(255,255,180),2)

    def _draw_inspect(self, canvas, cx, cy, r, c, bc, t):
        """Full Tony-Stark inspection panel"""
        pw, ph = 320, 240
        px = max(8, min(canvas.shape[1]-pw-8, cx - pw//2))
        py = max(60, min(canvas.shape[0]-ph-45, cy - ph//2))

        # Panel background
        ov = canvas.copy()
        cv2.rectangle(ov,(px,py),(px+pw,py+ph),(8,8,28),-1)
        cv2.addWeighted(ov,0.88,canvas,0.12,0,canvas)

        # Glowing border
        cv2.rectangle(canvas,(px,py),(px+pw,py+ph),c,2)
        for bw in [6,3]:
            ov2=canvas.copy()
            cv2.rectangle(ov2,(px-bw,py-bw),(px+pw+bw,py+ph+bw),c,1)
            cv2.addWeighted(ov2,0.08,canvas,0.92,0,canvas)

        # Corner brackets
        bk=18
        for bx,by,sx,sy in[(px,py,1,1),(px+pw,py,-1,1),(px,py+ph,1,-1),(px+pw,py+ph,-1,-1)]:
            cv2.line(canvas,(bx,by),(bx+sx*bk,by),bc,2)
            cv2.line(canvas,(bx,by),(bx,by+sy*bk),bc,2)

        # Title
        cv2.putText(canvas,f"[ {self.name} ]",(px+12,py+26),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,bc,2,cv2.LINE_AA)
        cv2.line(canvas,(px+10,py+34),(px+pw-10,py+34),c,1)

        # Rotating 3-D part visualisation (left side)
        vcx, vcy = px+80, py+130
        vr = 55
        sides = max(4, len(self.lm_ids)+1)
        ang = self.angle
        for i in range(sides):
            a1=math.radians(ang+i*360/sides)
            a2=math.radians(ang+(i+1)*360/sides)
            x1=vcx+int(vr*math.cos(a1)); y1=vcy+int(vr*0.45*math.sin(a1))
            x2=vcx+int(vr*math.cos(a2)); y2=vcy+int(vr*0.45*math.sin(a2))
            cv2.line(canvas,(x1,y1),(x2,y2),c,1)
            # verticals
            cv2.line(canvas,(x1,y1),(vcx,vcy-int(vr*0.75)),tuple(ch//2 for ch in c),1)
            cv2.line(canvas,(x1,y1),(vcx,vcy+int(vr*0.75)),tuple(ch//2 for ch in c),1)
            cv2.circle(canvas,(x1,y1),3,bc,-1)
        cv2.circle(canvas,(vcx,vcy),vr//3,bc,-1)
        cv2.circle(canvas,(vcx,vcy),vr//3+4,c,1)

        # Stats (right side)
        sx0 = px+170
        for i, line in enumerate(self.detail):
            key, _, val = line.partition(":")
            cv2.putText(canvas, key+":",(sx0, py+52+i*36),
                        cv2.FONT_HERSHEY_SIMPLEX,0.36,
                        tuple(ch//2 for ch in bc),1,cv2.LINE_AA)
            cv2.putText(canvas, val.strip(),(sx0, py+68+i*36),
                        cv2.FONT_HERSHEY_SIMPLEX,0.44,bc,1,cv2.LINE_AA)
            cv2.line(canvas,(sx0,py+72+i*36),(px+pw-12,py+72+i*36),
                     tuple(ch//4 for ch in c),1)

        # Live scan line
        scan_range = ph - 50
        scan = py+40 + int(((t*55) % scan_range))
        cv2.line(canvas,(px+2,scan),(px+pw-2,scan),
                 tuple(int(ch*0.6) for ch in c),1)

        # Zoom indicator
        cv2.putText(canvas, f"ZOOM x{self.scale:.1f}",
                    (px+pw-90, py+ph-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.35,c,1,cv2.LINE_AA)

    # ── draw when attached ────────────────────────────────────
    def draw_on_hand(self, canvas, pts):
        valid = [i for i in self.lm_ids if i < len(pts)]
        if not valid: return
        t   = time.time()
        pk  = 0.6+0.4*math.sin(t*2.5+self.alpha_pulse)
        flk = random.uniform(0.90,1.0)
        c   = tuple(int(ch*pk*flk) for ch in self.color)
        bc  = tuple(min(255,int(ch*1.35)) for ch in self.color)

        poly = [pts[i] for i in valid]
        arr  = np.array(poly, np.int32)

        # fill
        ov=canvas.copy()
        cv2.fillPoly(ov,[arr.reshape(-1,1,2)],tuple(ch//6 for ch in c))
        cv2.addWeighted(ov,0.45,canvas,0.55,0,canvas)
        if len(poly)>=3:
            cv2.polylines(canvas,[arr.reshape(-1,1,2)],True,c,1)

        # bones
        for a,b in CONNECTIONS:
            if a in valid and b in valid:
                cv2.line(canvas,pts[a],pts[b],c,2)
                ov2=canvas.copy()
                cv2.line(ov2,pts[a],pts[b],c,6)
                cv2.addWeighted(ov2,0.10,canvas,0.90,0,canvas)

        # joints
        for i in valid:
            cv2.circle(canvas,pts[i],7,bc,-1)
            for rr,a in [(12,0.15),(17,0.08)]:
                ov3=canvas.copy()
                cv2.circle(ov3,pts[i],rr,c,1)
                cv2.addWeighted(ov3,a,canvas,1-a,0,canvas)

        # update float origin
        self.x = sum(pts[i][0] for i in valid)/len(valid)
        self.y = sum(pts[i][1] for i in valid)/len(valid)
        self.origin_pts = [pts[i] for i in valid]


# ────────────────────────────────────────────────────────────────
# Gesture helpers
# ────────────────────────────────────────────────────────────────
def pinch_dist(lm):
    return dist2(lm[4][:2], lm[8][:2])

def palm_center(lm):
    return (int(lm[9][0]), int(lm[9][1]))

def get_gesture(fingers, lm):
    up = sum(fingers)
    pd = pinch_dist(lm)
    if pd < 38:                                    return "PINCH"
    if up == 0:                                    return "FIST"
    if up == 5:                                    return "OPEN"
    if fingers[1]==1 and up==1:                    return "POINT"
    if fingers[1]==1 and fingers[2]==1 and up==2:  return "TWO"
    return "OTHER"


# ────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ret, f = cap.read()
    H, W = f.shape[:2] if ret else (720, 1280)

    detector = HandDetector(maxHands=2, detectionCon=0.78, minTrackCon=0.65)
    parts = [HoloPart(d) for d in PART_DEFS]

    # Interaction state
    grabbed_part  = None
    grab_offset   = (0,0)
    last_pinch_c  = None      # last pinch midpoint (for drag)
    prev_two_dist = None      # two-hand spread distance
    prev_two_angle= None      # two-hand angle
    fist_timer    = 0
    msg, msg_t    = "", 0

    def notify(txt, dur=70):
        nonlocal msg, msg_t
        msg, msg_t = txt, dur

    print("\n=== IRON MAN SUIT EXPLORER ===")
    print("  FIST hold 1s   = detach nearest part")
    print("  OPEN hand      = reassemble all")
    print("  PINCH + drag   = grab & move part")
    print("  TWO fingers    = rotate grabbed part")
    print("  TWO hands      = pinch-zoom / rotate")
    print("  POINT          = highlight / inspect toggle")
    print("  Fast flick     = send part flying\n")

    last_palm = None
    last_palm_t = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]

        # Background — very dark blue tint
        bg = (frame * 0.12).astype(np.uint8)
        bg[:,:,0] = np.clip(bg[:,:,0].astype(int)+12, 0, 255)
        canvas = bg.copy()

        hands, _ = detector.findHands(frame, draw=False)

        h1 = hands[0] if len(hands)>0 else None
        h2 = hands[1] if len(hands)>1 else None

        gesture = "NONE"
        pinch_cx, pinch_cy = None, None

        # ── Single hand logic ────────────────────────────────
        if h1:
            lm1     = h1["lmList"]
            fingers1= detector.fingersUp(h1)
            gesture = get_gesture(fingers1, lm1)
            pts1    = [(int(lm1[i][0]),int(lm1[i][1])) for i in range(21)]
            pcx,pcy = palm_center(lm1)

            # Draw attached parts
            for p in parts:
                if p.attached:
                    p.draw_on_hand(canvas, pts1)

            # Wrist arc reactor
            t=time.time()
            pk=0.7+0.3*abs(math.sin(t*3))
            ac=(int(255*pk),int(200*pk),80)
            wx,wy=pts1[0]
            cv2.circle(canvas,(wx,wy),22,ac,2)
            cv2.circle(canvas,(wx,wy),11,ac,-1)

            # Arm energy lines
            for off in [-14,0,14]:
                ex1=wx+off; ey1=wy
                ex2=int(wx+off+(wx-pts1[9][0])*0.9)
                ey2=int(wy+(wy-pts1[9][1])*0.9)
                col=ac if off==0 else (int(255*pk*0.5),int(160*pk*0.5),40)
                cv2.line(canvas,(ex1,ey1),(ex2,ey2),col,1)

            # ── FIST — charge & detach ─────────────────────
            if gesture=="FIST":
                fist_timer=min(fist_timer+1, 55)
                prog=fist_timer/50
                cv2.ellipse(canvas,(pcx,pcy),(50,50),-90,0,int(prog*360),(0,200,255),3)
                cv2.putText(canvas,f"DETACH {int(prog*100)}%",
                            (pcx-55,pcy-65),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,200,255),1,cv2.LINE_AA)
                if fist_timer==50:
                    att=[p for p in parts if p.attached]
                    if att:
                        best=min(att, key=lambda p:dist2((p.x,p.y),(pcx,pcy)))
                        best.detach(pts1,
                                    fling_vx=random.uniform(-4,4),
                                    fling_vy=random.uniform(-6,-2))
                        notify(f"DETACHED: {best.name}")
                        fist_timer=60  # prevent instant re-trigger
            else:
                fist_timer=max(0,fist_timer-2)

            # ── OPEN — reassemble ──────────────────────────
            if gesture=="OPEN":
                floating=[p for p in parts if not p.attached]
                if floating:
                    for p in floating: p.reattach()
                    grabbed_part=None
                    notify("ALL PARTS REASSEMBLED")

            # ── PINCH — grab / drag / fling ────────────────
            if gesture=="PINCH":
                pinch_cx=int((lm1[4][0]+lm1[8][0])/2)
                pinch_cy=int((lm1[4][1]+lm1[8][1])/2)

                cv2.circle(canvas,(pinch_cx,pinch_cy),14,(255,240,80),2)
                cv2.circle(canvas,(pinch_cx,pinch_cy),5,(255,240,80),-1)

                if grabbed_part is None:
                    # Try to grab nearest floating part
                    floating=[p for p in parts if not p.attached]
                    if floating:
                        near=min(floating,key=lambda p:dist2((pinch_cx,pinch_cy),(p.x,p.y)))
                        if dist2((pinch_cx,pinch_cy),(near.x,near.y)) < near.radius*near.scale+50:
                            grabbed_part=near
                            near.grabbed=True
                            grab_offset=(near.x-pinch_cx, near.y-pinch_cy)

                if grabbed_part:
                    # Smooth follow
                    tx=pinch_cx+grab_offset[0]
                    ty=pinch_cy+grab_offset[1]
                    grabbed_part.x=lerp(grabbed_part.x,tx,0.35)
                    grabbed_part.y=lerp(grabbed_part.y,ty,0.35)

                    # Velocity for flick
                    if last_pinch_c:
                        grabbed_part.vx=(pinch_cx-last_pinch_c[0])*0.4
                        grabbed_part.vy=(pinch_cy-last_pinch_c[1])*0.4

                last_pinch_c=(pinch_cx,pinch_cy)

            else:
                # Release
                if grabbed_part:
                    grabbed_part.grabbed=False
                    grabbed_part=None
                last_pinch_c=None

            # ── TWO FINGERS — rotate grabbed part ──────────
            if gesture=="TWO" and grabbed_part:
                tip1=pts1[8]; tip2=pts1[12]
                ang=math.degrees(math.atan2(tip2[1]-tip1[1],tip2[0]-tip1[0]))
                grabbed_part.angle+=3
                grabbed_part.spin=3

            # ── POINT — inspect toggle ─────────────────────
            if gesture=="POINT":
                tip=(pts1[8][0],pts1[8][1])
                floating=[p for p in parts if not p.attached]
                if floating:
                    near=min(floating,key=lambda p:dist2(tip,(p.x,p.y)))
                    if dist2(tip,(near.x,near.y))<near.radius*near.scale+80:
                        # draw beam line
                        cv2.line(canvas,tip,(int(near.x),int(near.y)),near.color,1)
                        if not near.inspect:
                            near.inspect=True
                            near.target_scale=2.8
                            notify(f"INSPECTING: {near.name}")
                    # turn off others
                    for p in floating:
                        if p!=near:
                            p.inspect=False
                            if p.target_scale>1.5: p.target_scale=1.0

        # ── Two hand interaction ─────────────────────────────
        if h1 and h2:
            lm2   = h2["lmList"]
            pc1   = (int(lm1[4][0]+lm1[8][0])//2, int(lm1[4][1]+lm1[8][1])//2)
            pc2   = (int(lm2[4][0]+lm2[8][0])//2, int(lm2[4][1]+lm2[8][1])//2)

            two_d  = dist2(pc1,pc2)
            two_cx = (pc1[0]+pc2[0])//2
            two_cy = (pc1[1]+pc2[1])//2
            two_ang= math.degrees(math.atan2(pc2[1]-pc1[1],pc2[0]-pc1[0]))

            cv2.circle(canvas,pc1,10,(255,240,80),2)
            cv2.circle(canvas,pc2,10,(255,240,80),2)
            cv2.line(canvas,pc1,pc2,(100,100,60),1)

            # Find part near midpoint
            floating=[p for p in parts if not p.attached]
            if floating:
                near=min(floating,key=lambda p:dist2((two_cx,two_cy),(p.x,p.y)))

                if dist2((two_cx,two_cy),(near.x,near.y)) < near.radius*near.scale+100:
                    # PINCH ZOOM
                    if prev_two_dist is not None:
                        scale_delta = two_d / (prev_two_dist+0.001)
                        near.target_scale = max(0.5, min(4.5, near.target_scale*scale_delta))
                        near.inspect = near.target_scale > 1.8
                        # ROTATE
                    if prev_two_angle is not None:
                        ang_delta = two_ang - prev_two_angle
                        near.angle += ang_delta * 1.5
                        near.spin   = ang_delta * 0.5

                    # Pull to midpoint
                    near.x = lerp(near.x, two_cx, 0.15)
                    near.y = lerp(near.y, two_cy, 0.15)

            prev_two_dist  = two_d
            prev_two_angle = two_ang
        else:
            prev_two_dist  = None
            prev_two_angle = None

        # ── Physics + draw all floating parts ────────────────
        for p in parts:
            p.update(W, H)
            if not p.attached:
                p.draw(canvas)

        # ── Scanlines + bloom ────────────────────────────────
        for y in range(0,H,5):
            canvas[y]=(canvas[y]*0.68).astype(np.uint8)
        blur=cv2.GaussianBlur(canvas,(13,13),0)
        canvas=cv2.addWeighted(canvas,1.0,blur,0.38,0)

        # ── HUD ──────────────────────────────────────────────
        cv2.rectangle(canvas,(0,0),(W,52),(4,4,18),-1)
        n_att=sum(1 for p in parts if p.attached)
        sc=(0,240,100) if n_att==len(parts) else (0,160,255)
        cv2.putText(canvas,"STARK INDUSTRIES  //  HOLOGRAPHIC SUIT INTERFACE  //  MK-50",
                    (18,18),cv2.FONT_HERSHEY_SIMPLEX,0.48,(70,120,210),1,cv2.LINE_AA)
        cv2.putText(canvas,f"PARTS {n_att}/{len(parts)}  |  {gesture}  |  {time.strftime('%H:%M:%S')}",
                    (18,40),cv2.FONT_HERSHEY_SIMPLEX,0.46,sc,1,cv2.LINE_AA)

        # part list top-right
        for i,p in enumerate(parts):
            col=(0,220,80) if p.attached else p.color
            cv2.putText(canvas,f"{'▪' if p.attached else '○'} {p.name}",
                        (W-195,18+i*17),cv2.FONT_HERSHEY_SIMPLEX,0.33,col,1,cv2.LINE_AA)

        # Notification
        if msg_t>0:
            msg_t-=1
            a=min(1.0,msg_t/12)
            y_pos=H//2-100
            tw=cv2.getTextSize(msg,cv2.FONT_HERSHEY_SIMPLEX,0.8,2)[0][0]
            cv2.putText(canvas,f"  {msg}  ",
                        (W//2-tw//2-10,y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX,0.75,(255,255,200),2,cv2.LINE_AA)

        # Bottom help bar
        cv2.rectangle(canvas,(0,H-36),(W,H),(4,4,18),-1)
        cv2.putText(canvas,"FIST(hold)=detach | OPEN=rejoin | PINCH=grab&drag | POINT=inspect | 2HANDS=pinch-zoom&rotate | Q=quit",
                    (10,H-13),cv2.FONT_HERSHEY_SIMPLEX,0.35,(55,85,150),1,cv2.LINE_AA)

        cv2.imshow("Iron Man Suit Explorer", canvas)
        if cv2.waitKey(1)&0xFF in (ord('q'),27): break

    cap.release()
    cv2.destroyAllWindows()

if __name__=="__main__":
    main()