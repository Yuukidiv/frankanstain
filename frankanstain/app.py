"""Tk application. Rendering consumes measured joint positions, never an IK preview."""
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from types import SimpleNamespace

from PIL import Image, ImageTk
from .session import Log, ROOT
from .diagnostics import CameraReport
from .view import (View, W, H, BUTTONS, HOLD_BUTTON, FRONT, OBLIQUE,
                   VIEW_BUTTONS, VIEW_TOP, VIEW_BOTTOM)


def default_angles(session):
    return FRONT if session.mode == "camera" and session.camera_map == "mirror" else OBLIQUE


def style_mesh(model):
    """Recolour only the native viewer's copy of the FR3 model."""
    green = (.18, 1., .42)
    for i in range(model.nmat):
        name = model.mat(i).name
        if name == "red" or name.startswith("button_"):
            model.mat_rgba[i,:3] = green
            model.mat_emission[i] = .25
        elif name == "black":
            model.mat_rgba[i,:3] = .07
        elif name == "white":
            model.mat_rgba[i,:3] = .82
    joint_covers = {"fr3_link3", "fr3_link4", "fr3_link5", "fr3_link6"}
    black_id = model.mat("black").id
    green_id = model.mat("button_green").id
    for i in range(model.ngeom):
        if model.geom_matid[i] == black_id and model.body(model.geom_bodyid[i]).name in joint_covers:
            model.geom_matid[i] = green_id
        if model.geom_matid[i] >= 0:
            continue
        name = model.geom(i).name
        if name == "table":
            model.geom_rgba[i,:3] = .018
        elif name.endswith("_jaw_pad"):
            model.geom_rgba[i,:3] = green
        else:
            model.geom_rgba[i,:3] = model.geom_rgba[i,:3].mean()
    model.site("tcp").rgba[:3] = green


class MeshView:
    """Optional second window with the original meshes and its own display state."""
    def __init__(self, sim, angles):
        import mujoco
        import mujoco.viewer
        self.mj = mujoco
        self.model = copy(sim.model)
        style_mesh(self.model)
        self.fovy = self.model.vis.global_.fovy
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = sim.data.qpos
        mujoco.mj_forward(self.model, self.data)
        self.viewer = mujoco.viewer.launch_passive(
            self.model, self.data, show_left_ui=False, show_right_ui=False)
        self.set_view(angles)

    def set_view(self, angles):
        front = angles == FRONT
        with self.viewer.lock():
            cam = self.viewer.cam
            cam.lookat[:] = [.12, 0., .44 if front else .4]
            cam.distance = 1.4
            cam.azimuth = 90 if front else 115
            cam.elevation = 0 if front else -20
            cam.orthographic = int(front)
            self.model.vis.global_.orthographic = int(front)
            self.model.vis.global_.fovy = 1.14 if front else self.fovy

    def sync(self, session):
        if self.viewer.is_running():
            with self.viewer.lock():
                self.data.qpos[:] = session.sim.data.qpos
                self.data.time = session.sim.data.time
                self.mj.mj_forward(self.model, self.data)
                scene = self.viewer.user_scn
                self.mj.mjv_initGeom(scene.geoms[0], type=self.mj.mjtGeom.mjGEOM_SPHERE,
                                     size=[.011,0.,0.], pos=session.motion.target.p,
                                     mat=session.motion.target.r.flatten(), rgba=[1.,1.,1.,.45])
                scene.ngeom = 1
            self.viewer.sync()

    def close(self):
        self.viewer.close()


class Application:
    def __init__(self, window, session, log=None, native=False, diagnose=False):
        self.window, self.session = window, session
        self.log = Log(log) if log else None
        self.report = CameraReport(ROOT / "runs") if diagnose else None
        self.report_status = ""
        self.angles = default_angles(session)
        self.view = View(self.angles)
        self.mesh_view = MeshView(session.sim, self.angles) if native else None
        self.photo = None
        self.pressed = set()
        self.orbit = None
        self.space_blocked = False
        self.mouse_held = False
        self.renderer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dashboard")
        self.rendering = None
        self.generation = 0
        self.closed = False
        window.title("frankanstain   |   Franka Research 3   •   Simulation")
        window.configure(bg="#000000")
        self.scale = min(1., (window.winfo_screenheight()-95)/H,
                         (window.winfo_screenwidth()-40)/W)
        self.width, self.height = round(W*self.scale), round(H*self.scale)
        window.geometry(f"{self.width}x{self.height}")
        window.resizable(False, False)
        self.canvas = tk.Canvas(window, width=self.width, height=self.height,
                                bg="#000000", borderwidth=0, highlightthickness=0)
        self.canvas.pack()
        self.item = self.canvas.create_image(0,0,anchor="nw")
        window.bind("<KeyPress>", self.key_down)
        window.bind("<KeyRelease>", self.key_up)
        window.bind("<FocusOut>", self.blur)
        window.bind("<FocusIn>", self.focus)
        window.bind("<ButtonPress-1>", self.click)
        window.bind("<B1-Motion>", self.drag)
        window.bind("<ButtonRelease-1>", self.end_drag)
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.last = self.paint_time = None
        self.draw()
        window.after(10, self.tick)

    def close(self):
        if not self.closed:
            self.closed = True
            self.session.close()
            self.renderer.shutdown(wait=True, cancel_futures=True)
            if self.mesh_view:
                self.mesh_view.close()
            if self.log:
                self.log.close()
            if self.report:
                self.report.close()
            self.window.destroy()

    def focus(self, event=None):
        self.session.focused = True

    def blur(self, event=None):
        self.mouse_held = False
        if "space" in self.pressed:
            self.space_blocked = True
        self.pressed.clear()
        self.session.focus_lost()

    def switch(self, mode):
        self.mouse_held = False
        self.space_blocked |= "space" in self.pressed
        self.session.switch(mode)
        self.set_view(default_angles(self.session))
        self.last = None

    def set_view(self, angles):
        self.generation += 1
        self.orbit = None
        self.angles = angles
        self.paint_time = None
        if self.mesh_view and self.mesh_view.viewer.is_running():
            self.mesh_view.set_view(angles)

    def key_down(self, event):
        k = event.keysym.lower()
        if k in self.pressed:
            return
        self.pressed.add(k)
        s = self.session
        if k == "escape":
            self.close()
        elif k in ("1","2","3"):
            self.switch(("demo","manual","camera")[int(k)-1])
        elif k == "r":
            self.switch(s.mode)
        elif k == "f":
            self.set_view(OBLIQUE if self.angles == FRONT else FRONT)
        elif k == "space" and not self.space_blocked and not self.mouse_held:
            s.press(time.perf_counter())
        elif k in ("o","k") and s.mode != "demo":
            if k == "o":
                s.clutch.rotate = not s.clutch.rotate
                s.interrupt("Rotation changed. Re-engage")
            elif s.camera:
                s.interrupt("Recalibrating")
                s.samples.clear()
                s.camera.calibrate()
        else:
            s.keys.add(k)

    def key_up(self, event):
        k = event.keysym.lower()
        self.pressed.discard(k)
        self.session.keys.discard(k)
        if k == "space":
            self.space_blocked = False
            if not self.mouse_held:
                self.session.release()

    def click(self,event):
        self.canvas.focus_set()
        x,y = event.x/self.scale,event.y/self.scale
        for start,width,mode,_ in BUTTONS:
            if start <= x <= start+width and 19 <= y <= 59:
                self.switch(mode)
                return
        if self.session.mode == "camera" and VIEW_TOP <= y <= VIEW_BOTTOM:
            for x1,x2,angles,_ in VIEW_BUTTONS:
                if x1 <= x <= x2:
                    self.set_view(angles)
                    return
        x1,y1,x2,y2 = HOLD_BUTTON
        if self.session.mode == "camera" and x1<=x<=x2 and y1<=y<=y2:
            if "space" not in self.pressed and not self.mouse_held:
                self.mouse_held = True
                self.session.press(time.perf_counter())
            return
        if 24<x<778 and 81<y<616:
            self.orbit = (event.x,event.y,*self.angles)

    def drag(self,event):
        if self.orbit is not None:
            x,y,a,b = self.orbit
            self.angles = (max(-1.35,min(1.35,a+(event.x-x)*.008)),
                           max(.01,min(1.1,b+(event.y-y)*.005)))

    def end_drag(self,event):
        self.orbit = None
        if self.mouse_held:
            self.mouse_held = False
            self.session.release()

    def _snapshot(self):
        """Only immutable measurements go to PIL. Tk and MuJoCo stay on the main thread."""
        state = copy(self.session)
        state.clutch = copy(state.clutch)
        state.motion = copy(state.motion)
        state.history = tuple(state.history)
        pose = state.sim.pose()
        state.sim = SimpleNamespace(q=state.sim.q, width=state.sim.width, pose=lambda: pose)
        state.space_blocked = self.space_blocked
        state.angles = self.angles
        return state

    def _render(self, state):
        self.view.set_angles(state.angles)
        im = self.view.draw(state)
        if self.scale < 1:
            im = im.resize((self.width,self.height),Image.Resampling.BILINEAR)
        return im

    def _display(self, im):
        self.photo = ImageTk.PhotoImage(im, master=self.window)
        self.canvas.itemconfigure(self.item, image=self.photo)

    def draw(self):
        """Synchronous first paint when opening the window."""
        if self.mesh_view:
            self.mesh_view.sync(self.session)
        self._display(self._render(self._snapshot()))

    def _paint_if_ready(self, now):
        # Never queue renders. Slow redraws must not starve input polling.
        if self.rendering is not None:
            if not self.rendering.done():
                return
            im = self.rendering.result()
            self.rendering = None
            if self.paint_generation == self.generation:
                self._display(im)
        # Leave headroom for the detector on lower frame-rate machines.
        rate = 30
        if self.session.mode == "camera":
            rate = max(10, min(24, self.session.input_hz*1.25))
        if self.paint_time is None or now-self.paint_time >= 1/rate:
            self.paint_time = now
            if self.mesh_view:
                self.mesh_view.sync(self.session)
            self.paint_generation = self.generation
            self.rendering = self.renderer.submit(self._render, self._snapshot())

    def tick(self):
        if self.closed:
            return
        now = time.perf_counter()
        dt = now-self.last if self.last else .01
        self.last = now
        s = self.session
        if s.mode == "demo":
            dt = min(dt, .075)
        if dt > 0:
            s.step(now, dt)
        if self.log:
            self.log.write(s)
        if self.report:
            self.report.update(s, now, dt)
            status = self.report.status(now)
            if status != self.report_status:
                self.window.title(f"frankanstain   |   Simulazione   |   {status}")
                self.report_status = status
        self._paint_if_ready(now)
        self.window.after(4, self.tick)


def run(session, log, native=False, diagnose=False):
    app = Application(tk.Tk(), session, log, native, diagnose)
    try:
        app.window.mainloop()
    finally:
        app.close()
