"""Exercise the actual Tk window, with the window hidden and no camera access."""
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from frankanstain.app import Application
from frankanstain.kinematics import Kinematics
from frankanstain.session import Session
from frankanstain.vision import Observation
from frankanstain.view import FRONT, OBLIQUE, VIEW_BUTTONS, VIEW_TOP, VIEW_BOTTOM, View


class UiTests(unittest.TestCase):
    def test_front_projects_right_and_up_without_depth_drift(self):
        view = View(FRONT)
        p = [.3, 0., .5]
        x,y = view.xy(p)
        self.assertEqual(view.xy([.3, .15, .5]), (x,y))
        self.assertGreater(view.xy([.4, 0., .5])[0], x)
        self.assertLess(view.xy([.3, 0., .6])[1], y)

    def test_mode_switch_keyboard_and_blur(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        s = Session(Kinematics())
        app = Application(root,s)
        try:
            root.update_idletasks()
            app.key_down(SimpleNamespace(keysym="2"))
            self.assertEqual(s.mode,"manual")
            app.draw()
            app.key_down(SimpleNamespace(keysym="space"))
            self.assertTrue(s.clutch.active)
            app.blur()
            self.assertFalse(s.clutch.active)
            app.key_down(SimpleNamespace(keysym="space"))
            self.assertFalse(s.clutch.active)
            app.key_up(SimpleNamespace(keysym="space"))
            app.key_down(SimpleNamespace(keysym="space"))
            self.assertTrue(s.clutch.active)
            app.key_up(SimpleNamespace(keysym="space"))
            self.assertFalse(s.clutch.active)
            with patch("frankanstain.session.Camera") as stub:
                stub.return_value.sample.return_value = Observation(0.,reason="Test camera")
                app.key_down(SimpleNamespace(keysym="3"))
                s.step(1.,.01)
                app.draw()
                from time import perf_counter
                from frankanstain.view import HOLD_BUTTON
                x1,y1,x2,y2 = HOLD_BUTTON
                click = SimpleNamespace(x=(x1+x2)*app.scale/2,y=(y1+y2)*app.scale/2)
                stub.return_value.sample.return_value = Observation(
                    perf_counter(),True,handedness="Right",valid_frames=5,width=.08)
                app.click(click)
                self.assertTrue(s.clutch.active)
                self.assertEqual(app.angles, FRONT)
                anchor = s.clutch.anchor
                app.key_down(SimpleNamespace(keysym="f"))
                self.assertEqual(app.angles, OBLIQUE)
                app.key_up(SimpleNamespace(keysym="f"))
                app.draw()
                app.key_down(SimpleNamespace(keysym="f"))
                app.key_up(SimpleNamespace(keysym="f"))
                self.assertEqual(app.angles, FRONT)
                app.draw()
                self.assertIs(s.clutch.anchor, anchor)
                self.assertTrue(s.clutch.active)
                app.end_drag(click)
                self.assertFalse(s.clutch.active)
                for x1,x2,angles,_ in reversed(VIEW_BUTTONS):
                    app.click(SimpleNamespace(x=(x1+x2)*app.scale/2,
                                              y=(VIEW_TOP+VIEW_BOTTOM)*app.scale/2))
                    self.assertEqual(app.angles, angles)
                app.key_down(SimpleNamespace(keysym="k"))
                stub.return_value.calibrate.assert_called_once()
                app.key_down(SimpleNamespace(keysym="1"))
                stub.return_value.close.assert_called_once()
                self.assertEqual(s.mode,"demo")
        finally:
            app.close()
