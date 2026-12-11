"""Projection from the two fisheye lenses of an Insta360 X6 (.insv) to a virtual camera view.

- Stream 1 = lens facing the court ("front"), stream 0 = opposite lens ("back").
- Equidistant model r = f * theta for each lens; the two images are blended at the 90 degree seam.
- The world frame is levelled with tilt/roll/yaw0/pitch0 from camera.json (one calibration per mount).
- Virtual view: yaw (right +), pitch (up +), horizontal FOV, 'rect' or 'stereo' (stereographic) projection.
"""
import numpy as np
from common import CAMERA

LENS = {
    "front": dict(cx=1917.2, cy=1882.3, rc=1998.8),   # image circle centre and radius (3840x3840 frames)
    "back": dict(cx=1920.2, cy=1914.1, rc=2021.0),
}
LENS_FOV_DEG = CAMERA.get("lens_fov", 208.0)   # calibrated on the ceiling seam
TILT_DEG = CAMERA.get("tilt", 40.0)            # tilt towards the court (calibrated on doors and light poles)
ROLL_DEG = CAMERA.get("roll", 6.0)             # sideways rotation of the camera on its pole
YAW0_DEG = CAMERA.get("yaw0", 0.0)             # horizontal rotation: puts the net at yaw 0
PITCH0_DEG = CAMERA.get("pitch0", 0.0)         # world pitch correction (camera mounted leaning forward/back)
BLEND_DEG = 6.0                                # width of the blend between the two lenses


def _Rx(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _Rz(a):
    a = np.radians(a); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def world_to_lens(tilt=None, roll=None, yaw0=None):
    """Rotation from world vectors to the front-lens frame (y down, z forward)."""
    tilt = TILT_DEG if tilt is None else tilt
    roll = ROLL_DEG if roll is None else roll
    yaw0 = YAW0_DEG if yaw0 is None else yaw0
    return _Rz(roll) @ _Rx(tilt) @ _Ry(yaw0) @ _Rx(PITCH0_DEG)


def view_rays(out_w, out_h, hfov, proj):
    xs = np.arange(out_w) - (out_w - 1) / 2
    ys = np.arange(out_h) - (out_h - 1) / 2
    X, Y = np.meshgrid(xs, ys)
    h = np.radians(hfov) / 2
    if proj == "rect":
        f = (out_w / 2) / np.tan(h)
        v = np.stack([X / f, Y / f, np.ones_like(X)], -1)
    else:
        f = (out_w / 2) / (2 * np.tan(h / 2))
        r = np.hypot(X, Y) / f
        th = 2 * np.arctan(r / 2)
        ph = np.arctan2(Y, X)
        s = np.sin(th)
        v = np.stack([s * np.cos(ph), s * np.sin(ph), np.cos(th)], -1)
    return v.reshape(-1, 3)


def make_maps(out_w, out_h, yaw, pitch, hfov, proj="stereo", tilt=None, roll=None, lens_fov=None):
    """Return (mx_front, my_front, mx_back, my_back, w_front) for cv2.remap on the two lenses."""
    lens_fov = lens_fov or LENS_FOV_DEG
    v = view_rays(out_w, out_h, hfov, proj)
    R = world_to_lens(tilt, roll) @ _Ry(yaw) @ _Rx(pitch)    # pitch up = looking up (negative y)
    v = v @ R.T
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    out, thetas = [], {}
    for name, sign in (("front", 1), ("back", -1)):
        L = LENS[name]
        f = L["rc"] / np.radians(lens_fov / 2)
        vx, vy, vz = v[:, 0] * sign, v[:, 1], v[:, 2] * sign
        th = np.arccos(np.clip(vz, -1, 1))
        ph = np.arctan2(vy, vx)
        r = f * th
        out.append((L["cx"] + r * np.cos(ph)).reshape(out_h, out_w).astype(np.float32))
        out.append((L["cy"] + r * np.sin(ph)).reshape(out_h, out_w).astype(np.float32))
        thetas[name] = np.degrees(th)
    # weight of the front lens: 1 inside, fades around 90 degrees
    wf = np.clip((90 + BLEND_DEG / 2 - thetas["front"]) / BLEND_DEG, 0, 1)
    out.append(wf.reshape(out_h, out_w).astype(np.float32))
    return out


def render(front, back, maps):
    import cv2
    mxf, myf, mxb, myb, wf = maps
    a = cv2.remap(front, mxf, myf, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if wf.min() >= 1.0:
        return a
    b = cv2.remap(back, mxb, myb, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w = wf[..., None]
    return (a * w + b * (1 - w)).astype(np.uint8)


def lens_theta(px, py, lens="front", lens_fov=None):
    """Angle (degrees) from the lens axis: used to keep only the pixels a lens 'owns'."""
    lens_fov = lens_fov or LENS_FOV_DEG
    L = LENS[lens]; f = L["rc"] / np.radians(lens_fov / 2)
    return np.degrees(np.hypot(np.asarray(px) - L["cx"], np.asarray(py) - L["cy"]) / f)


def pixel_to_world(px, py, tilt=None, roll=None, lens_fov=None, lens="front"):
    """Pixel of a lens (front or back) -> world (yaw, pitch) in degrees."""
    lens_fov = lens_fov or LENS_FOV_DEG
    L = LENS[lens]
    f = L["rc"] / np.radians(lens_fov / 2)
    dx, dy = np.asarray(px) - L["cx"], np.asarray(py) - L["cy"]
    th = np.hypot(dx, dy) / f
    ph = np.arctan2(dy, dx)
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    if lens == "back":   # same convention as make_maps: x and z flipped
        v = v * np.array([-1.0, 1.0, -1.0])
    w = v @ world_to_lens(tilt, roll)  # inverse (orthogonal matrix)
    yaw = np.degrees(np.arctan2(w[..., 0], w[..., 2]))
    pitch = np.degrees(np.arcsin(np.clip(-w[..., 1], -1, 1)))
    return yaw, pitch
