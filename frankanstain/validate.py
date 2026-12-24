"""Deterministic scripted trials. No camera or GUI needed."""
import numpy as np
from PIL import Image, ImageDraw

from .control import Pose, exp, log, norm
from .session import Session, COURSE, STAGES, INTERVAL, DURATION, Log
from .view import View, label, TEXT, MUTED, GREEN, PANEL, BG, LINE


def plot(path, backend, traces):
    im = Image.new("RGB",(1100,850),BG)
    d = ImageDraw.Draw(im)
    label(d,(38,40),"FR3     /     Scripted motion",24,TEXT,True)
    label(d,(38,76),f"{backend}   ·   Cartesian displacement and rotation from home",16,MUTED)
    for x,name,color in ((745,"Requested",TEXT),(916,"Measured",GREEN)):
        d.line((x,49,x+25,49),color,4)
        label(d,(x+33,48),name,15,color,True)
    values = np.asarray(traces)
    for i,axis in enumerate(("X","Y","Z","Rx","Ry","Rz","Gap")):
        y = 110 + 98*i
        d.rounded_rectangle((36,y,1064,y+86),8,PANEL)
        label(d,(54,y+28),axis,17,TEXT,True)
        label(d,(54,y+55),"deg" if i in (3,4,5) else "mm",13,MUTED)
        lo,hi = ((-80,80) if i<3 else (-40,40) if i<6 else (0,80))
        x0 = 157
        for n in range(10):
            x = x0+98*n
            d.line((x,y+8,x,y+78),LINE)
            if i==6:
                label(d,(x,y+103),f"{2*n} s",14,MUTED,False,"mm")
        for value in (lo,hi):
            label(d,(142,y+43-(value-(hi+lo)/2)*62/(hi-lo)),value,12,MUTED,False,"rm",True)
        for k,color in enumerate((TEXT,GREEN)):
            pts = [(x0+882*(t+1)/len(values),y+74-62*(v-lo)/(hi-lo))
                   for t,v in enumerate(values[:,k,i])]
            d.line(pts, color, 3 if k==0 else 2)
    im.save(path)


def verify(sim, out=None, log_path=None):
    if out:
        out.mkdir(parents=True, exist_ok=False)
        log_path = log_path or out / "telemetry.csv"
    s = Session(sim)
    logger = Log(log_path) if log_path else None
    view = View() if out else None
    frames, traces, errors = [], [], []
    fps = 60
    print(f"Scripted palm input | {s.backend} | {fps} Hz simulation input")
    print("Stage              position mm    angle deg    gap error mm")
    try:
        for tick in range(1, int(DURATION*fps)+1):
            s.step(tick/fps, 1/fps)
            if not s.clutch.active:
                raise RuntimeError(f"Trial stopped at {s.elapsed:.2f} s: {s.clutch.reason}")
            if logger:
                logger.write(s)
            pose = Pose.read(sim)
            origin = s.motion.origin
            if sim.collision(sim.q, sim.width):
                raise RuntimeError(f"Contact at {s.elapsed:.2f} s")
            if tick % int(fps*INTERVAL) == 0:
                i = len(errors)
                ideal = COURSE[i]
                dp = norm((pose.p-origin.p)*1000 - ideal[:3])
                r_goal = exp(np.deg2rad(ideal[3:6])) @ origin.r
                angle = np.rad2deg(norm(log(pose.r @ r_goal.T)))
                gap = abs(pose.width*1000 - ideal[6])
                errors.append((dp, angle, gap))
                print(f"{STAGES[i]:17s}{dp:11.3f}{angle:14.3f}{gap:15.3f}")
            if out:
                traces.append([np.r_[(p.p-origin.p)*1000, np.rad2deg(log(p.r@origin.r.T)), p.width*1000]
                               for p in (s.motion.target, pose)])
                if tick % 6 == 0:
                    im = view.draw(s)
                    frames.append(im.quantize(192, dither=Image.Dither.NONE))
    finally:
        s.close()
        if logger:
            logger.close()
    passed = bool(np.all(np.asarray(errors) <= [5.,3.,2.]) and s.hits>=5)
    result = "PASS" if passed else "FAIL"
    print(f"{result} | tolerances 5 mm, 3 degrees and 2 mm at each settled waypoint")
    if out:
        frames[0].save(out/"demo.gif", save_all=True, append_images=frames[1:],
                       loop=0, duration=100, optimize=True)
        plot(out/"tracking.png", s.backend, traces)
        with open(out/"results.md","w",encoding="utf-8") as f:
            f.write(f"# {s.backend} verification · {result}\n\n")
            f.write("Synthetic palm poses at 60 Hz. Each row compares the measured tool pose "
                    "with the intended waypoint after two seconds, including filtering and IK. "
                    "Pass limits are 5 mm, 3° and 2 mm of jaw aperture error. "
                    "These results do not measure webcam accuracy or physical robot performance.\n\n")
            f.write("| Stage | Position error (mm) | Angle error (°) | Jaw gap error (mm) |\n"
                    "|---|---:|---:|---:|\n")
            for name,(pos,rot,gap) in zip(STAGES,errors):
                f.write(f"| {name} | {pos:.3f} | {rot:.3f} | {gap:.3f} |\n")
            f.write("\n![Position, rotation and gripper traces](tracking.png)\n")
    return 0 if passed else 1
