# Kinematics verification · PASS

Synthetic palm poses at 60 Hz. Each row compares the measured tool pose with the intended waypoint after two seconds, including filtering and IK. Pass limits are 5 mm, 3° and 2 mm of jaw aperture error. These results do not measure webcam accuracy or physical robot performance.

| Stage | Position error (mm) | Angle error (°) | Jaw gap error (mm) |
|---|---:|---:|---:|
| Home | 0.000 | 0.000 | 0.000 |
| Lift | 1.458 | 0.002 | 0.000 |
| Reach | 1.460 | 0.004 | 0.000 |
| Traverse | 1.194 | 0.002 | 0.000 |
| Return | 1.453 | 0.001 | 0.000 |
| Roll | 1.147 | 0.733 | 0.783 |
| Pitch & pinch | 1.153 | 0.771 | 0.000 |
| Yaw & carry | 1.268 | 0.846 | 0.000 |
| Release | 1.192 | 0.930 | 0.000 |

![Position, rotation and gripper traces](tracking.png)
