"""Portable orthographic view of the measured joint state for either backend."""
from functools import lru_cache
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .kinematics import frames
from .control import log, norm, Pose
from .session import INTERVAL, DURATION, FIST_HOLD

W, H = 1160, 750
BG = "#000000"
GREEN = "#42FF80"
TEXT = "#F4F7F5"
MUTED = "#9BAFA2"
PANEL = "#070B08"
LINE = "#23362A"
GUIDE = "#37654A"
AXES = (TEXT, GREEN, "#AFC5B6")
BUTTONS = ((425, 109, "demo", "1  DEMO"), (538, 133, "manual", "2  TASTIERA"),
           (675, 116, "camera", "3  CAMERA"))
DEMO_STAGES = ("Inizio", "Salita", "Avanzamento", "Traslazione", "Rientro",
               "Rollio", "Inclinazione e presa", "Rotazione e trasporto", "Rilascio")
HOLD_BUTTON = (811,654,1033,704)
FRONT = (0., 0.)
OBLIQUE = (.62, .36)
VIEW_BUTTONS = ((46,154,FRONT,"Frontale"),(155,215,OBLIQUE,"3D"))
VIEW_TOP, VIEW_BOTTOM = 562, 600


def camera_status(s):
    """Distinguish detection, calibration, permission to move and a latched stop."""
    trouble = {
        "No hand": "Mostra una mano aperta",
        "Show only one hand": "Lascia una sola mano nell'inquadratura",
        "Unclear handedness": "Mostra il palmo aperto con il pollice visibile",
        "Use calibrated hand or recalibrate": "Mostra il palmo iniziale o ricalibra con K",
        "Keep entire hand in frame": "Inquadra tutta la mano, polso incluso",
        "Palm landmarks inconsistent": "Raddrizza il palmo e tienilo ben illuminato",
        "Reduce palm tilt": "Riduci l'inclinazione del palmo",
        "Face palm toward camera": "Rivolgi il palmo verso la webcam",
        "Hold still to calibrate": "Tieni il palmo fermo per la calibrazione",
        "Move closer to the camera": "Avvicina la mano alla webcam",
        "Stale input": "Flusso video interrotto",
        "Processing too slow": "Elaborazione oltre 300 ms. Chiudi le app pesanti",
        "Tracking interrupted": "Tracciamento interrotto",
        "Stale control tick": "Controllo in ritardo",
        "Hand moved too fast": "Movimento troppo rapido",
        "Hand changed": "Mano cambiata",
        "Outside workspace": "Limite di movimento raggiunto",
        "Orientation limit": "Limite di rotazione raggiunto",
        "Joint limit": "Limite di un giunto",
        "Unreachable target": "Posizione irraggiungibile",
        "Predicted contact": "Contatto previsto",
        "Rotation changed. Re-engage": "Rotazione modificata",
        "Recalibrating": "Ricalibrazione in corso",
        "Starting camera": "Avvio della webcam",
    }
    if s.clutch.active:
        hint = "Muovi la mano. Rilascia per fermarti."
        if not s.clutch.grip_ready:
            hint = "Braccio attivo. Regola il pizzico per agganciare la pinza."
        return "Controllo attivo", hint, "Rilascia per fermare"
    if s.home_returned:
        hint = "Pinza aperta. Rilascia il comando e riapri la mano prima di ripartire."
        return "Posizione iniziale", hint, "Reset eseguito"
    if s.limit_reason:
        cause = trouble[s.limit_reason]
        if s.fist_progress > 0:
            return "Reset in corso", "Mantieni il pugno chiuso. Apri la mano per annullare.", "Pugno chiuso"
        if s.need_open:
            hint = "Apri la mano, poi chiudila a pugno."
        elif s.input_error:
            hint = "Mostra il palmo o premi R per il reset."
        else:
            hint = f"Per il reset chiudi il pugno per {FIST_HOLD:g} s o premi R."
        return "Limite raggiunto", cause + ". " + hint, "Rilascia il comando" if s.clutch.held else "Tieni premuto qui"
    if getattr(s, "space_blocked", False) and not s.clutch.held:
        return "In pausa", "Premi e rilascia Spazio dopo il cambio di finestra", "Tieni premuto qui"
    if s.clutch.held and s.pending is None:
        if s.ready and s.clutch.reason in (
                "Unclear handedness", "Use calibrated hand or recalibrate", "No hand",
                "Keep entire hand in frame", "Show only one hand", "Stale input"):
            return "In pausa", "Mano rilevata di nuovo. Rilascia e premi ancora per ripartire.", "Rilascia il comando"
        cause = trouble.get(s.clutch.reason, s.clutch.reason)
        return "In pausa", cause + ". Rilascia, poi attendi Pronto.", "Rilascia il comando"
    if s.ready:
        return "Pronto", "Tieni premuto Spazio o il pulsante a destra e muovi la mano.", "Tieni premuto qui"
    if s.obs and s.obs.calibration is not None:
        percent = int(100*s.obs.calibration)
        message = f"Palmo fermo a {s.camera_options[1]*100:.0f} cm  ·  Calibrazione {percent}%"
    elif s.obs and s.obs.valid and not s.input_error:
        message = "Mano rilevata. Attendi tre fotogrammi stabili."
    else:
        message = trouble.get(s.input_error, s.input_error) or "Avvio della webcam"
    if s.pending is not None:
        return "Calibrazione", message + "  ·  Mantieni premuto", "Mantieni premuto"
    return "In attesa", message, "Tieni premuto qui"


@lru_cache(None)
def font(size, bold=False, mono=False):
    for base, regular, strong, fixed in [
            ("C:/Windows/Fonts", "segoeui", "segoeuib", "consola"),
            ("/usr/share/fonts/truetype/dejavu", "DejaVuSans", "DejaVuSans-Bold", "DejaVuSansMono"),
            ("/System/Library/Fonts/Supplemental", "Arial", "Arial Bold", "Courier New")]:
        name = fixed if mono else strong if bold else regular
        if mono and bold and fixed == "consola":
            name = "consolab"
        p = Path(base) / (name + ".ttf")
        if p.exists():
            return ImageFont.truetype(str(p), size, layout_engine=ImageFont.Layout.BASIC)
    return ImageFont.load_default(size=size)


def label(d, xy, text, size=14, color=TEXT, bold=False, anchor="lm", mono=True):
    d.text(xy, str(text), font=font(size, bold, mono), fill=color, anchor=anchor)


def dot(d, xy, r, color, outline=None, width=1):
    x, y = xy
    d.ellipse((x-r, y-r, x+r, y+r), color, outline, width)


def point(v):
    return int(round(v[0])), int(round(v[1]))


# Smooth diffuse and rim lighting for the rounded link housings.
@lru_cache(120)
def ball(radius, color):
    y, x = np.mgrid[-radius:radius+1,-radius:radius+1] / radius
    z = np.sqrt(np.maximum(0, 1-x*x-y*y))
    light = np.maximum(0, -.38*x-.71*y+.57*z)
    intensity = .56 + .48*light + .14*(1-z)**3
    rgb = np.clip(intensity[...,None]*np.array(color) + 35*light[...,None]**15, 0, 255)
    return Image.fromarray(np.dstack((rgb, 255*(z>0))).astype("uint8"))


WHITE = (230, 238, 232)
DARK = (53, 61, 55)
BLACK = (18, 24, 20)
LIME = (66, 255, 128)


def capsule(im, start, end, radius, color):
    """Rounded, shaded link with projected endpoints."""
    a, b = np.array(start, float), np.array(end, float)
    diff = b - a
    length = max(norm(diff), .1)
    n = np.array([-diff[1], diff[0]]) / length
    d = ImageDraw.Draw(im)
    r = round(radius)
    if length > 1:
        ax, ay = start
        bx, by = end
        nx, ny = map(float, n)
        for i in range(-r, r+1):
            t = i/r
            z = math.sqrt(max(0, 1-t*t))
            val = .55 + .52*max(0., .69*z - t*(.38*nx+.61*ny)) + .09*z**14
            col = tuple(min(255, int(k*val)) for k in color)
            d.line((ax+nx*i,ay+ny*i,bx+nx*i,by+ny*i), fill=col, width=2)
    disk = ball(r, color)
    for v in (a, b):
        im.paste(disk, point(v-r), disk)


class View:
    """Drag the main view horizontally to orbit, vertically to change elevation."""
    def __init__(self, angles=OBLIQUE):
        self.angles = None
        self.set_angles(angles)

    def set_angles(self, angles):
        if self.angles == angles:
            return
        self.angles = angles
        self.front = angles == FRONT
        self.scale = 475 if self.front else 515
        a, b = angles
        sn, cs = math.sin, math.cos
        self.proj = np.array([[cs(a), sn(a), 0],
                              [sn(a)*sn(b), -cs(a)*sn(b), -cs(b)]])
        center = [.12, 0., .44] if self.front else [.12, 0., .40]
        self.origin = np.array([373, 265]) - self.scale * (self.proj @ center)
        self.background = self.floor()

    def xy(self, p):
        return point(self.origin + self.scale * (self.proj @ p))

    def floor(self):
        img = Image.new("RGB",(754,535),BG)
        d = ImageDraw.Draw(img)
        if self.front:
            # True XZ elevation. A floor grid would collapse to a single line.
            bx, by = self.xy([0,0,0])
            for i in range(-9, 11):
                x, y = self.xy([i*.1, 0., i*.1])
                for j in range(1,10):
                    y = by-round(j*.1*self.scale)
                    if 184 <= x <= 604:
                        d.line((x-1,y,x+1,y),LINE)
                        d.line((x,y-1,x,y+1),LINE)
            d.line((16,by,738,by),LINE)
            d.line((bx-64,by,bx+64,by),GUIDE,2)
            return img
        for i in range(-12, 13):
            c = "#122218" if i % 5 == 0 else "#09130D"
            for swap in (True, False):
                line = [[i*.10, t, 0] if swap else [t, i*.10, 0] for t in (-1.25, 1.25)]
                d.line([self.xy(p) for p in line], fill=c)
        for r in (.34,.52):
            ring = [self.xy([r*math.cos(u),r*math.sin(u),.001]) for u in np.linspace(0, 2*np.pi, 140)]
            d.line(ring, fill=LINE)
        bx, by = self.xy([0,0,0])
        d.ellipse((bx-71,by-23,bx+71,by+23),BG,GUIDE)
        return img

    def model(self, s):
        im = self.background.copy()
        q = s.sim.q
        chain = frames(q)
        joints = [p for p, _ in chain]
        tcp, rot = s.sim.pose()
        axis = rot[:, 2]
        side = rot[:, 1]
        flange = tcp - .1034 * axis
        d = ImageDraw.Draw(im)
        def tube(a, b, r, c=WHITE):
            capsule(im, self.xy(a), self.xy(b), self.scale*r, c)
        def cap(p, r, normal):
            tube(p,p,r,WHITE)
            # Project circular bearing faces onto the view plane.
            perp = np.cross(normal, [1.,0.,0.] if abs(normal[0]) < .8 else [0.,1.,0.])
            perp /= norm(perp)
            other = np.cross(normal,perp)
            toward = -np.cross(self.proj[0], self.proj[1])
            sign = 1 if normal @ toward >= 0 else -1
            if abs(normal @ toward) < .24:
                return
            center = p + normal * sign * r*.64
            pts = np.linspace(0, 2*math.pi, 28)
            circle = (np.cos(pts)[:,None]*perp + np.sin(pts)[:,None]*other) @ self.proj.T
            for scale, col in ((.74,"#4D5C50"),(.68,"#101512"),(.57,GREEN),
                               (.51,"#111C15"),(.34,"#202E25"),(.12,GREEN)):
                poly = circle * scale*r*self.scale + self.xy(center)
                d.polygon(list(map(tuple,poly)),col)
        def box(center, half, color):
            vertices = np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])
            corners = (center + (half*vertices) @ rot.T)
            depth = corners @ (-np.cross(self.proj[0],self.proj[1]))
            faces = [(0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5)]
            for f in sorted(faces,key=lambda v: depth[list(v)].mean()):
                idx = faces.index(f)
                val = (.71,.85,.96,.78,1.,.61)[idx]
                d.polygon([self.xy(corners[k]) for k in f],
                          tuple(int(ch*val) for ch in color), outline=LINE)
        # Ground projection and base mounting plate.
        ground = [tcp[0],tcp[1],0]
        u,v = self.xy(ground)
        d.ellipse((u-16,v-4,u+16,v+4),outline=GUIDE)
        tx,ty = self.xy(tcp)
        for y in range(ty+13,v-6,9):
            d.line((tx,y,tx,y+3), GUIDE, 1)
        for z,r,h,c in ((0,.097,.019,"#18221B"),(.016,.095,.023,"#87948B"),
                        (.036,.087,.025,"#25352A"),(.058,.080,.012,GREEN)):
            x,y = self.xy([0,0,z])
            rr = self.scale*r
            b = rr*math.sin(self.angles[1])
            for dy in range(int(h*self.scale)):
                d.ellipse((x-rr,y-b-dy,x+rr,y+b-dy),c)
        a,b,c,e,f = [joints[i] for i in (0,2,3,4,6)]
        tube([0.,0.,.099], a, .065)
        tube(a,b,.055)
        tube(b,c,.053)
        tube(c,e,.048)
        tube(e,f,.045)
        tube(f,flange,.042,DARK)
        for j,r in ((1,.076),(3,.065),(5,.058)):
            cap(chain[j][0],r,chain[j][1][:,2])
        tube(f, f*.58+flange*.42,.046)
        tube(flange-.012*axis,flange+.008*axis,.039,BLACK)
        box(flange+.035*axis,[.029,.067,.022],WHITE)
        box(flange+.056*axis,[.025,.063,.005],DARK)
        for sign in (-1,1):
            gap = .5*s.sim.width
            box(tcp + sign*side*(gap+.009) - .017*axis,[.011,.007,.029],(165,182,169))
            box(tcp + sign*side*(gap+.0015),[.012,.003,.012],LIME)
        # World-space target and actual traces.
        if len(s.history)>1:
            for i, color in [(0,TEXT),(1,GREEN)]:
                d.line([self.xy(pair[i]) for pair in s.history],color,width=2)
        if s.mode != "demo" and s.hits < 10:
            self.goal_marker(d,self.xy(s.goal))
        for i, col in enumerate(AXES):
            d.line([(tx,ty),self.xy(tcp+.061*rot[:,i])],col,width=2)
        dot(d,self.xy(s.motion.target.p),8,None,TEXT,2)
        dot(d,(tx,ty),4,GREEN,BLACK,1)
        # Depth is hidden in the front projection. Show measured and desired Y
        # separately at the same scale, with the origin at the home position.
        if self.front:
            goal_y = s.goal[1] if s.mode != "demo" and s.hits < 10 else None
            self.depth_gauge(d, tcp[1], s.motion.target.p[1], s.motion.origin.p[1], goal_y)
            if s.mode == "camera" and s.clutch.last is not None:
                self.displacements(d, s.clutch, tcp)
        for i,col in enumerate(AXES):
            if self.front and i == 1:
                continue
            base = np.array([70,447])
            tip = base + self.proj[:,i]*36
            d.line((point(base),point(tip)),col,3)
            label(d,point(base+1.4*(tip-base)),"XYZ"[i],12,col,True,"mm")
        return im

    @staticmethod
    def displacements(d, clutch, tcp):
        """Keep the last comparison visible on release, until the next press."""
        hand = clutch.hand_delta(clutch.last)
        tool = tcp - clutch.base.p
        d.line((34,146,172,146),LINE)
        title = "Movimento" if clutch.active else "Ultima prova"
        label(d,(34,107),title.upper() + " / MM",14,GREEN,True)
        for x, name in ((113,"Mano"),(172,"Pinza")):
            label(d,(x,135),name,13,MUTED,False,"rm")
        for row, i in enumerate((0,2,1)):
            y = 161 + 26*row
            label(d,(34,y),"XYZ"[i],15,AXES[i],True)
            for x, value in ((113,hand[i]),(172,tool[i])):
                mm = round(1000*value)
                label(d,(x,y),f"{mm:+d}" if mm else "0",16,TEXT,False,"rm",True)

    @staticmethod
    def goal_marker(d, xy):
        x,y = xy
        for dx in (-1,1):
            for dy in (-1,1):
                d.line([(x+dx*7,y+dy*12),(x+dx*12,y+dy*12),(x+dx*12,y+dy*7)],GREEN,2)

    def depth_gauge(self, d, actual, target, home, goal):
        x, y = 677, 242
        def mark(val):
            return y - round(500*(val-home))
        d.line((628,77,726,77),LINE)
        label(d,(x,101),"Profondità Y",14,AXES[1],True,"mm")
        label(d,(x,126),"+Y   lontano",13,MUTED,False,"mm")
        label(d,(x,358),"-Y   vicino",13,MUTED,False,"mm")
        d.line((x,y-95,x,y+95),LINE,2)
        for i in range(-3,4):
            width = 17 if i == 0 else 8
            d.line((x-width,y+i*25,x+width,y+i*25),GUIDE,2)
        d.line((x,y,x,mark(actual)),GREEN,4)
        if goal is not None:
            self.goal_marker(d,(x,mark(goal)))
        dot(d,(x,mark(target)),9,None,TEXT,2)
        dot(d,(x,mark(actual)),5,GREEN,BLACK,1)
        label(d,(x,384),f"{round(1000*(actual-home)):+d} mm",16,TEXT,True,"mm",True)

    def draw(self, s):
        canvas = Image.new("RGB",(W,H),BG)
        d = ImageDraw.Draw(canvas)
        active = s.clutch.active and not s.paused
        state = ("Demo attiva" if s.mode == "demo" else "Controllo attivo") if active else "In pausa"
        if s.mode == "camera":
            state, instruction, hold_text = camera_status(s)
        accent = GREEN if active or state in ("Pronto", "Posizione iniziale", "Reset in corso") else TEXT

        # A single navigation line leaves the full canvas black behind the arm.
        d.line([(29,28),(39,38),(29,48)],GREEN,3)
        d.line((43,48,55,48),GREEN,3)
        label(d,(69,38),"frankan",27,TEXT,True)
        label(d,(69 + font(27, True, True).getlength("frankan"),38),"stain",27,GREEN,True)
        label(d,(280,39),"FR3  /  SIM",14,MUTED)
        d.line((24,71,1136,71),LINE)
        for x,w,k,t in BUTTONS:
            on = s.mode == k
            label(d,(x+w//2,39),t,16,GREEN if on else MUTED,on,"mm")
            if on:
                d.line((x+10,70,x+w-10,70),GREEN,3)
        label(d,(1108,39),state.upper(),16,accent,True,"rm")
        dot(d,(1126,39),5,accent if active or state == "Pronto" else BG,accent,2)

        canvas.paste(self.model(s),(24,81))
        label(d,(46,110),"Franka Research 3",20,TEXT,True)
        label(d,(46,137),s.backend.upper()+"  /  "+("6 DOF" if s.clutch.rotate else "3 DOF")+"  +  PINZA",13,MUTED)
        dot(d,(678,110),4,GREEN)
        dot(d,(678,135),6,None,TEXT,1)
        label(d,(694,110),"Pinza",14,TEXT)
        label(d,(694,135),"Target",14,TEXT)
        if s.mode == "demo":
            t = s.elapsed
            i = min(len(DEMO_STAGES)-1,int(t/INTERVAL))
            label(d,(46,575),f"{i+1:02d} / {DEMO_STAGES[i]}",17,TEXT,True)
            label(d,(753,575),f"{t:04.1f} / {DURATION:.0f} s",14,MUTED,False,"rm")
            d.line((47,598,754,598),LINE,2)
            d.line((47,598,47+int(707*t/DURATION),598),GREEN,2)
        elif s.mode == "camera":
            d.rectangle((38,559,763,606),BG)
            for x1,x2,angles,name in VIEW_BUTTONS:
                selected = (angles == FRONT) == self.front
                label(d,((x1+x2)//2,581),name.upper(),15,GREEN if selected else MUTED,True,"mm")
                if selected:
                    d.line((x1+8,599,x2-8,599),GREEN,2)
            label(d,(228,581),"[F]",13,MUTED)
            hints = (("X","destra"),("Z","su"),("-Y","verso webcam")) if s.camera_map == "mirror" else (
                     ("X","destra"),("Y","su"),("Z","verso webcam"))
            for x,(axis,action) in zip((284,391,465),hints):
                label(d,(x,581),axis,15,GREEN,True)
                label(d,(x+25,581),action,14,TEXT)
            label(d,(750,581),f"Mete {s.hits}/10",14,MUTED,False,"rm")
        else:
            label(d,(46,582),"Raggiungi il mirino" if s.hits<10 else "Percorso completato",16,TEXT,True)
            label(d,(750,582),f"Mete {s.hits}/10",16,GREEN,True,"rm")

        d.line((792,94,792,602),LINE)
        self._input_panel(d, canvas, s)
        self._telemetry(d, s)
        d.line((24,628,1136,628),LINE)
        if s.mode == "demo":
            main = "Spazio  /  Avvia o metti in pausa la demo"
            sub = "1  Demo    2  Tastiera    3  Webcam    F  Vista    R  Ricomincia"
            if not s.clutch.active:
                main = s.clutch.reason + "   /   Premi R per ricominciare"
        elif s.mode == "camera":
            main = instruction
            sub = "K  Calibra    O  Rotazione    R  Reset    F  Vista    Spazio  Movimento"
            if s.fist_progress > 0:
                x1,y1,x2,y2 = HOLD_BUTTON
                d.rectangle(HOLD_BUTTON,outline=GREEN)
                d.rectangle((x1+1,y2-6,x1+1+int((x2-x1-2)*s.fist_progress),y2-1),GREEN)
                label(d,(922,677),f"RESET   {int(s.fist_progress*100):02d}%",16,GREEN,True,"mm")
            else:
                d.rectangle(HOLD_BUTTON,GREEN if active else BG,outline=accent,width=1)
                label(d,(922,679),hold_text.upper(),15,BG if active else accent,True,"mm")
        else:
            main = "Tieni premuto Spazio e usa i tasti di movimento."
            if active:
                main = "Controllo da tastiera attivo. Rilascia Spazio per fermarti."
            elif s.clutch.held:
                main = s.clutch.reason + "   /   Rilascia Spazio o premi R"
            sub = "O  Rotazione    R  Reset    F  Vista    Trascina per ruotare la scena"
        label(d,(32,662),">",20,GREEN,True)
        label(d,(56,662),main,15 if len(main) > 73 else 16,accent,True)
        label(d,(56,695),sub,14,MUTED)
        label(d,(1125,680),"ESC  Esci",14,MUTED,True,"rm")
        return canvas

    def _input_panel(self, d, canvas, s):
        title = {"camera":"WEBCAM", "manual":"TASTIERA", "demo":"MANO VIRTUALE"}[s.mode]
        label(d,(818,109),title,16,GREEN,True)
        if s.mode == "camera":
            label(d,(1116,109),f"{s.input_hz:.1f} Hz   {s.lag_ms:.0f} ms",14,MUTED,False,"rm")
            if s.obs and s.obs.image is not None and s.input_error != "Stale input":
                img = Image.fromarray(np.ascontiguousarray(s.obs.image[:,:,::-1]))
                img.thumbnail((300,174))
                x,y = 966-img.width//2, 222-img.height//2
                canvas.paste(img,(x,y))
                for u,v,dx,dy in ((x,y,1,1),(x+img.width,y,-1,1),
                                  (x,y+img.height,1,-1),(x+img.width,y+img.height,-1,-1)):
                    d.line([(u+dx*13,v),(u,v),(u,v+dy*13)],GREEN,2)
            elif s.camera and s.camera.failure:
                label(d,(966,202),"Webcam non disponibile",17,TEXT,True,"mm")
                label(d,(966,231),"Premi 2 per usare la tastiera",14,MUTED,False,"mm")
            else:
                label(d,(966,218),"In attesa della webcam",16,MUTED,False,"mm")
            msg = f"Palmo  {-s.obs.position[2]*100:.0f} cm" if s.obs and s.obs.valid and not s.input_error else "Inquadra un solo palmo"
            if s.obs and s.obs.valid and s.obs.fist:
                msg = "Pugno chiuso"
            label(d,(818,330),msg,14,TEXT)
            if s.obs and s.obs.result_time is not None:
                label(d,(1116,330),f"Max {s.obs.gap_limit*1000:.0f} ms",13,MUTED,False,"rm")
        elif s.mode == "manual":
            for j,(a,b) in enumerate((("X   /   Y","A D   /   W S"),("Altezza Z","Q E"),
                                      ("Rollio / beccheggio","↑ ↓   /   ← →"),("Imbardata","Z X"),("Chiudi / apri","C V"))):
                label(d,(818,151+36*j),a,14,MUTED)
                label(d,(1116,151+36*j),b,15,TEXT,True,"rm")
        elif s.obs:
            self._virtual_hand(d,s.obs)
            label(d,(966,331),"Sequenza simulata",14,MUTED,False,"mm")

    @staticmethod
    def _telemetry(d, s):
        d.line((818,354,1116,354),LINE)
        label(d,(818,380),"POSA PINZA",16,GREEN,True)
        pose = Pose.read(s.sim)
        angle = np.rad2deg(log(pose.r @ s.motion.origin.r.T))
        error = norm(pose.p - s.motion.target.p)*1000
        label(d,(1116,380),f"Errore {error:.1f} mm",14,MUTED,False,"rm")
        for i,x in enumerate((818,923,1028)):
            for y,name,v,unit in [(410,"XYZ"[i],pose.p[i]*1000," mm"),
                                   (470,("Rx","Ry","Rz")[i],angle[i],"°")]:
                label(d,(x,y),name,14,MUTED,True)
                label(d,(x,y+22),f"{0 if abs(v)<.05 else v:.1f}"+unit,16,TEXT,False)
        d.line((818,522,1116,522),LINE)
        label(d,(818,550),"APERTURA",16,GREEN,True)
        label(d,(1116,550),f"{pose.width*1000:.1f} mm",16,TEXT,False,"rm")
        d.rectangle((818,578,1116,583),LINE)
        fill = int(pose.width/.08*298)
        if fill:
            d.rectangle((818,578,818+fill,583),GREEN)

    @staticmethod
    def _virtual_hand(d, obs):
        # Articulated wireframe illustration of the programmed pinch and palm orientation.
        center = np.array([957,239]) + obs.position[:2]*[220,-170]
        def pt(x,y,z=0):
            v = obs.rotation @ [x,y,z]
            return point(center + [v[0]+.2*v[2],-v[1]-.12*v[2]])
        gap = obs.width / .08
        fingers = [[(0,-38),(-34,-20),(-49,1),(-51,16),(-41-23*gap,36-11*gap)],
                   [(0,-38),(-24,17),(-30,47),(-34,47+18*gap),(-41+6*gap,36+47*gap)],
                   [(0,-38),(-6,21),(-5,56),(-6,78),(-5,97)],
                   [(0,-38),(13,19),(19,54),(22,74),(24,87)],
                   [(0,-38),(31,10),(40,35),(45,51),(49,63)]]
        for finger in fingers:
            pts = [pt(*p) for p in finger]
            d.line(pts,GUIDE,2)
            for p in pts:
                dot(d,p,3,TEXT)
        d.line([pt(*f[1]) for f in fingers[1:]],GREEN,2)
        a,b = pt(*fingers[0][-1]),pt(*fingers[1][-1])
        d.line([a,b],TEXT,2)
        for p in (a,b):
            dot(d,p,4,TEXT)
        dot(d,pt(0,0),5,GREEN)
