#!/usr/bin/env python3
"""Shared R1Arm hardware, camera, keyboard and deployment utilities.

Importing this module does not open cameras, serial ports or DDS channels.
The ACT deployment entry point is eval_r1_arm_act_v2.py.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import inspect
import json
import os
import queue
import select
import sys
import threading
import time
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np

if __package__:
    from .r1arm_run_log import RunLog
else:
    from r1arm_run_log import RunLog


STATE_KEY = "observation.state"
HEAD_KEY = "observation.images.head_left"
WRIST_KEY = "observation.images.wrist_right"
IMAGE_KEYS = (HEAD_KEY, WRIST_KEY)
JOINT_NAMES = ("J1", "J2", "J3", "J4", "J5", "J6", "J7", "dex1_gripper_joint")
ARM_DOF = 7
ACTION_DOF = 8
DEX1_REAL_RANGE = 5.0
DEX1_SIM_OPEN = 0.0245
DEX1_SIM_CLOSE = -0.02


def _load_file_module(name: str, path: Path) -> ModuleType:
    """Load one SDK module without importing r1arm_teleop/robot/__init__.py."""
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class SdkLayout:
    root: Path
    teleop_root: Path
    bridge: Path
    calibration: Path
    motor_library: Path

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "SdkLayout":
        root = args.sdk_root.expanduser().resolve()
        teleop_root = getattr(args, "teleop_root", None) or root / "r1arm_teleop"
        teleop_root = teleop_root.expanduser().resolve()
        arm_root = root if (root / "thirdparty/motor_controller").is_dir() else root / "r1_arm"
        bridge = (
            args.bridge_lib.expanduser().resolve()
            if args.bridge_lib
            else teleop_root / "build/r1arm_sdk_bridge/libr1arm_sdk_bridge.so"
        )
        calibration = (
            args.calib.expanduser().resolve()
            if args.calib
            else arm_root / "config/joint_calib.txt"
        )
        motor_library = arm_root / "thirdparty/motor_controller/lib/libmotor_controller.so.0"
        return cls(root, teleop_root, bridge, calibration, motor_library)

    def validate(self) -> None:
        for label, path in (
            ("SDK root", self.root),
            ("teleop root", self.teleop_root),
            ("bridge library", self.bridge),
            ("calibration", self.calibration),
            ("motor controller library", self.motor_library),
        ):
            if not path.exists():
                raise FileNotFoundError(f"{label} not found: {path}")


@dataclass(frozen=True)
class R1ArmModules:
    sdk: ModuleType
    config: ModuleType
    dex1: ModuleType | None


def load_r1arm_modules(layout: SdkLayout, *, require_dex1: bool) -> R1ArmModules:
    """Load the copied SDK and compensate for its old absolute build RPATH."""
    layout.validate()
    ctypes.CDLL(str(layout.motor_library), mode=ctypes.RTLD_GLOBAL)
    sdk = _load_file_module("_r1arm_deploy_sdk", layout.teleop_root / "robot/r1arm_sdk.py")
    config = _load_file_module("_r1arm_deploy_config", layout.teleop_root / "robot/r1arm_config.py")

    dex1 = None
    if require_dex1:
        vendor_sdk = layout.teleop_root / "third_party/unitree_sdk2_python"
        if str(layout.teleop_root) not in sys.path:
            sys.path.insert(0, str(layout.teleop_root))
        if str(vendor_sdk) not in sys.path:
            sys.path.insert(0, str(vendor_sdk))
        try:
            dex1 = _load_file_module(
                "_r1arm_deploy_dex1", layout.teleop_root / "robot/eef/dex1_single.py"
            )
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"Dex1 DDS dependency is missing ({exc}). Install cyclonedds==0.10.2 "
                f"in this environment; the vendored unitree_sdk2py is under {vendor_sdk}."
            ) from exc
    return R1ArmModules(sdk=sdk, config=config, dex1=dex1)


def resolve_checkpoint(path: Path) -> Path:
    from lerobot.utils.constants import PRETRAINED_MODEL_DIR
    path = path.expanduser().resolve()
    if path.is_symlink():
        path = path.resolve()
    nested = path / PRETRAINED_MODEL_DIR
    if nested.is_dir():
        path = nested
    required = (path / "config.json", path / "model.safetensors")
    missing = [str(item) for item in required if not item.is_file()]
    if missing:
        raise FileNotFoundError(f"Checkpoint is incomplete; missing {missing}")
    return path


def load_checkpoint_stats(checkpoint: Path, action_dim: int = ACTION_DOF) -> dict[str, np.ndarray]:
    from safetensors.torch import load_file
    config_path = checkpoint / "policy_preprocessor.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint preprocessor config: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    state_file = None
    for step in config.get("steps", []):
        if step.get("registry_name") == "normalizer_processor":
            state_file = step.get("state_file")
            break
    if not state_file:
        raise ValueError("Checkpoint preprocessor has no normalizer state file")
    tensors = load_file(str(checkpoint / state_file))
    keys = (
        "observation.state.min",
        "observation.state.max",
        "action.min",
        "action.max",
    )
    missing = [key for key in keys if key not in tensors]
    if missing:
        raise ValueError(f"Checkpoint normalizer is missing statistics: {missing}")
    stats = {key: tensors[key].cpu().numpy().astype(np.float64) for key in keys}
    for key, value in stats.items():
        if value.shape != (action_dim,) or not np.all(np.isfinite(value)):
            raise ValueError(f"Checkpoint statistic {key!r} must be finite shape ({action_dim},)")
    for prefix in ("observation.state", "action"):
        if np.any(stats[f"{prefix}.min"] > stats[f"{prefix}.max"]):
            raise ValueError(f"Checkpoint statistic {prefix!r} has min > max")
    return stats


class DeployKeyboard:
    """Non-blocking TTY keyboard: Space=chunk, p=continuous, h=hold, q=quit."""

    def __init__(self) -> None:
        self._commands: queue.Queue[str] = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._old_settings: list[Any] | None = None
        self._last_space_t = 0.0
        self._space_debounce_s = 0.6
        self._close_lock = threading.Lock()
        self.enabled = False

    def start(self) -> None:
        if not sys.stdin.isatty():
            print("Warning: stdin is not a TTY; keyboard disabled (type commands will not work)")
            return
        try:
            import termios
            import tty
        except ImportError:
            print("Warning: termios/tty unavailable; keyboard control disabled")
            return
        self._fd = sys.stdin.fileno()
        self._old_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        self._running = True
        self.enabled = True
        self._thread = threading.Thread(target=self._loop, name="deploy-keyboard", daemon=True)
        self._thread.start()

    def _push(self, command: str) -> None:
        while not self._commands.empty():
            try:
                self._commands.get_nowait()
            except queue.Empty:
                break
        self._commands.put(command)

    def _handle_char(self, ch: str) -> None:
        if ch == "\x03":
            self._push("quit")
            print("\n[key] Ctrl+C → quit", flush=True)
            return
        if ch == " ":
            now = time.monotonic()
            if now - self._last_space_t < self._space_debounce_s:
                return
            self._last_space_t = now
            self._push("chunk")
            print("\n[key] Space → 执行一个完整 chunk，然后 hold", flush=True)
        elif ch in ("p", "P"):
            self._push("continuous")
            print("\n[key] p → 持续执行完整 chunk（播完立刻再预测）", flush=True)
        elif ch in ("h", "H"):
            self._push("hold")
            print("\n[key] h → hold", flush=True)
        elif ch in ("q", "Q", "\x1b"):
            self._push("quit")
            print("\n[key] quit", flush=True)

    def _loop(self) -> None:
        while self._running:
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.05)
            except (ValueError, OSError):
                return
            if not ready:
                continue
            for _ in range(8):
                ch = sys.stdin.read(1)
                if not ch:
                    break
                self._handle_char(ch)
                try:
                    more, _, _ = select.select([sys.stdin], [], [], 0.0)
                except (ValueError, OSError):
                    break
                if not more:
                    break

    def feed_cv_key(self, key_code: int) -> None:
        if key_code < 0:
            return
        if key_code == 27:
            self._handle_char("\x1b")
            return
        self._handle_char(chr(key_code & 0xFF))

    def poll(self) -> str | None:
        try:
            return self._commands.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        with self._close_lock:
            self._running = False
            thread = self._thread
            self._thread = None
            fd = self._fd
            old = self._old_settings
            self._fd = None
            self._old_settings = None
            self.enabled = False
        if thread is not None:
            thread.join(timeout=0.5)
        if fd is not None and old is not None:
            try:
                import termios

                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            except Exception:
                pass


def _display_usable() -> bool:
    """True only if OpenCV/Qt highgui is likely to work (broken DISPLAY crashes Qt)."""
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return False
    try:
        import subprocess

        result = subprocess.run(
            ["xdpyinfo"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=0.5,
            check=False,
        )
        return result.returncode == 0
    except Exception:
        return False


def _v4l_device_name(device: str) -> str:
    """Best-effort sysfs camera name for /dev/videoN or by-id symlink."""
    try:
        resolved = Path(device).expanduser().resolve()
    except OSError:
        return ""
    name_path = Path("/sys/class/video4linux") / resolved.name / "name"
    try:
        return name_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _annotate_preview_tile(bgr: np.ndarray, label: str) -> np.ndarray:
    out = bgr.copy()
    cv2.putText(
        out,
        label,
        (8, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (40, 220, 40),
        2,
        cv2.LINE_AA,
    )
    return out


def _image_stats(rgb: np.ndarray) -> str:
    arr = np.asarray(rgb)
    return (
        f"shape={tuple(arr.shape)} dtype={arr.dtype} "
        f"mean={arr.mean():.1f} std={arr.std():.1f} "
        f"min={int(arr.min())} max={int(arr.max())}"
    )


_PREVIEW_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>R1Arm ACT cameras</title>
<style>
body{margin:0;background:#111;color:#ddd;font:14px/1.4 sans-serif}
header{padding:10px 14px;background:#1c1c1c}
img{display:block;width:100%;max-width:1920px;margin:0 auto;background:#000}
code{color:#9f9}
</style></head><body>
<header>R1Arm ACT live preview — __CAMERA_LABELS__
(live camera frames; inference images are recorded with each action chunk)</header>
<img src="/stream.mjpg" alt="Policy cameras"/>
</body></html>
"""


class CameraPreview:
    """Live dual-camera preview that never blocks the control loop.

    Default path: JPEG file + HTTP MJPEG in a background thread (open in browser).
    Optional OpenCV ``imshow`` is off by default — Qt highgui has stalled this
    deploy loop on the workstation desktop session.
    """

    WINDOW_NAME = "R1Arm ACT: head_left | wrist_right"

    def __init__(
        self,
        keyboard: DeployKeyboard,
        *,
        jpeg_path: Path,
        enable_gui: bool,
        http_host: str,
        http_port: int,
        image_labels: tuple[str, ...] = ("head_left", "wrist_right"),
        frame_provider=None,
    ) -> None:
        self._keyboard = keyboard
        self._jpeg_path = jpeg_path
        self._enable_gui = bool(enable_gui)
        self._http_host = http_host
        self._http_port = int(http_port)
        self.image_labels = image_labels
        self._frame_provider = frame_provider
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._jpeg_bytes: bytes | None = None
        self._running = False
        self._gui_failed = False
        self._last_encode = 0.0
        self._worker: threading.Thread | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None

    def start(self) -> None:
        self._jpeg_path.parent.mkdir(parents=True, exist_ok=True)
        if self._enable_gui and not _display_usable():
            print(
                "Warning: DISPLAY is not usable; OpenCV window disabled "
                f"(browser/JPEG preview still on).",
                flush=True,
            )
            self._enable_gui = False
        self._running = True
        self._worker = threading.Thread(target=self._worker_loop, name="camera-preview", daemon=True)
        self._worker.start()
        url = None
        if self._http_port > 0:
            url = self._start_http()
        parts = [f"JPEG {self._jpeg_path}"]
        if url:
            parts.append(f"browser {url}")
        if self._enable_gui:
            parts.append(f"OpenCV '{self.WINDOW_NAME}' (unsafe; can stall)")
        print("Camera preview: " + " | ".join(parts), flush=True)
        if url:
            print(f"  → VS Code: Browser: Open Integrated Browser / Simple Browser: Show → {url}", flush=True)

    def _start_http(self) -> str | None:
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path in ("/", "/index.html"):
                    body = _PREVIEW_HTML.replace("__CAMERA_LABELS__", " | ".join(preview.image_labels)).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path in ("/stream.mjpg", "/stream"):
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                    )
                    self.end_headers()
                    try:
                        while preview._running:
                            with preview._lock:
                                payload = preview._jpeg_bytes
                            if payload is None:
                                time.sleep(0.05)
                                continue
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(payload)}\r\n\r\n".encode())
                            self.wfile.write(payload)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return
                    return
                if self.path in ("/snapshot.jpg", "/preview.jpg"):
                    with preview._lock:
                        payload = preview._jpeg_bytes
                    if payload is None:
                        self.send_error(503, "no frame yet")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_error(404)

        try:
            self._httpd = ThreadingHTTPServer((self._http_host, self._http_port), Handler)
        except OSError as exc:
            print(f"Warning: preview HTTP server failed ({exc})", flush=True)
            self._httpd = None
            return None
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever, name="camera-preview-http", daemon=True
        )
        self._http_thread.start()
        host = "127.0.0.1" if self._http_host in ("0.0.0.0", "::") else self._http_host
        return f"http://{host}:{self._httpd.server_port}/"

    def update(self, head_rgb: np.ndarray, wrist_rgb: np.ndarray) -> None:
        self.update_images(dict(zip(self.image_labels, (head_rgb, wrist_rgb), strict=True)))

    def update_images(self, images: dict[str, np.ndarray]) -> None:
        if not self._running:
            return
        preview = np.hstack([
            _annotate_preview_tile(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), label + " (policy)")
            for label, rgb in images.items()
        ])
        with self._lock:
            self._frame = preview

    def pump_gui(self) -> None:
        """Optional OpenCV window. Off by default — do not use for deploy."""
        if not self._enable_gui or self._gui_failed or not self._running:
            return
        with self._lock:
            frame = None if self._frame is None else self._frame
        if frame is None:
            return
        try:
            cv2.imshow(self.WINDOW_NAME, frame)
            key_code = cv2.waitKey(1) & 0xFF
            if key_code != 255:
                self._keyboard.feed_cv_key(key_code)
        except Exception as exc:
            print(f"Warning: OpenCV GUI disabled ({exc})", flush=True)
            self._gui_failed = True
            self._enable_gui = False

    def _worker_loop(self) -> None:
        while self._running:
            if self._frame_provider is not None and time.monotonic() - self._last_encode >= 0.05:
                try:
                    self.update_images(self._frame_provider())
                except Exception as exc:
                    print(f"Warning: live preview sampling stopped ({exc})", flush=True)
                    self._frame_provider = None
            with self._lock:
                frame = None if self._frame is None else self._frame.copy()
            if frame is None:
                time.sleep(0.02)
                continue
            now = time.monotonic()
            if now - self._last_encode >= 0.05:
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    payload = buf.tobytes()
                    with self._lock:
                        self._jpeg_bytes = payload
                    try:
                        self._jpeg_path.write_bytes(payload)
                    except Exception as exc:
                        print(f"Warning: failed to write preview JPEG ({exc})", flush=True)
                    self._last_encode = now
            time.sleep(0.01)

    def close(self) -> None:
        self._running = False
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=1.0)
            self._http_thread = None
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None
        if self._enable_gui:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def warn_camera_roles(
    head_device: str, wrist_device: str, *, allow_swapped: bool
) -> None:
    """Training maps SN0002 USB → head_left, D405 RealSense → wrist_right."""
    head_name = _v4l_device_name(head_device)
    wrist_name = _v4l_device_name(wrist_device)
    print(f"  head_left camera:   {head_device}  ({head_name or 'unknown'})")
    print(f"  wrist_right camera: {wrist_device}  ({wrist_name or 'unknown'})")
    head_l = head_name.lower()
    wrist_l = wrist_name.lower()
    head_is_realsense = "realsense" in head_l
    wrist_is_usb = "usb" in wrist_l or "1080p" in wrist_l or "sn0002" in wrist_l
    if head_is_realsense and wrist_is_usb:
        msg = (
            "cameras look SWAPPED vs training.\n"
            "  Expected: --head-camera = SN0002 1080P USB (scene)\n"
            "            --wrist-camera = Intel RealSense D405 (wrist)\n"
            "  Your command has head=RealSense and wrist=USB — policy vision is wrong.\n"
            "  Fix example:\n"
            "    --head-camera /dev/v4l/by-id/"
            "usb-SN0002_1080P_USB_Camera_46435000_P030C00_SN0002-video-index0 \\\n"
            "    --wrist-camera /dev/v4l/by-id/"
            "usb-Intel_R__RealSense_TM__Depth_Camera_405_"
            "Intel_R__RealSense_TM__Depth_Camera_405_255323077216-video-index4"
        )
        if allow_swapped:
            print(f"Warning: {msg}\n  continuing because --allow-swapped-cameras", flush=True)
        else:
            print(f"ERROR: {msg}", flush=True)
            raise RuntimeError("head/wrist cameras appear swapped; refusing to run")
    elif head_is_realsense:
        print(
            "Warning: head_left looks like RealSense; training uses USB scene cam there",
            flush=True,
        )
    elif wrist_is_usb:
        print(
            "Warning: wrist_right looks like USB scene cam; training uses RealSense there",
            flush=True,
        )


def _parse_camera_device(value: str) -> str | int:
    return int(value) if value.isdecimal() else value


def _transform_frame(
    frame: np.ndarray,
    *,
    width: int,
    height: int,
    rotate: int,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> np.ndarray:
    if rotate == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rotate == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if flip_horizontal:
        frame = cv2.flip(frame, 1)
    if flip_vertical:
        frame = cv2.flip(frame, 0)
    if frame.shape[:2] != (height, width):
        interpolation = cv2.INTER_AREA if frame.shape[0] > height else cv2.INTER_LINEAR
        frame = cv2.resize(frame, (width, height), interpolation=interpolation)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


class LatestTeleopCamera:
    """Reuse the calibrated teleop camera backend; expose RGB with a local timestamp."""

    def __init__(self, teleop_root, spec, *, width, height, fps, rotate,
                 flip_horizontal, flip_vertical, fourcc):
        module = _load_file_module('_pi05_local_camera',
                                   Path(teleop_root) / 'teleop/local_camera_client.py')
        parsed = module.parse_camera_spec(spec)
        if (parsed.width, parsed.height, parsed.fps) != (width, height, fps):
            raise ValueError('Head camera spec must match configured dimensions and FPS')
        if parsed.backend == 'realsense' and parsed.device not in ('', 'auto'):
            import pyrealsense2 as rs
            serials = [device.get_info(rs.camera_info.serial_number)
                       for device in rs.context().query_devices()]
            if parsed.device not in serials:
                raise ValueError(f'RealSense SDK serial {parsed.device!r} not found; '
                                 f'available SDK serials: {serials}. '
                                 'Use the SDK serial, not the /dev/v4l/by-id USB serial.')
        self.name = parsed.key
        self.width, self.height = width, height
        self.rotate, self.flip_horizontal, self.flip_vertical = rotate, flip_horizontal, flip_vertical
        self.camera = module.LocalCameraSubscriber((parsed,))
        self.camera.start()

    def wait(self, timeout):
        self.camera.resolve_active(timeout)
        if self.camera.inactive or not self.camera.active_keys:
            raise RuntimeError(f'Head camera unavailable: {self.camera.inactive}')

    def latest_with_timestamp(self, max_age):
        frame, _, _, mono_ns, _ = self.camera.workers[0].snapshot()
        timestamp = mono_ns / 1e9
        if frame is None or time.monotonic() - timestamp > max_age:
            raise RuntimeError('Head camera has no fresh frame')
        return _transform_frame(frame, width=self.width, height=self.height,
                                rotate=self.rotate, flip_horizontal=self.flip_horizontal,
                                flip_vertical=self.flip_vertical), timestamp

    def close(self):
        self.camera.close()


class LatestOpenCVCamera:
    def __init__(
        self,
        name: str,
        device: str,
        *,
        width: int,
        height: int,
        fps: float,
        fourcc: str,
        rotate: int,
        flip_horizontal: bool,
        flip_vertical: bool,
    ) -> None:
        self.name = name
        self.device = device
        self.width = int(width)
        self.height = int(height)
        self.rotate = int(rotate)
        self.flip_horizontal = bool(flip_horizontal)
        self.flip_vertical = bool(flip_vertical)
        if len(fourcc) != 4:
            raise ValueError("Camera fourcc must contain exactly four characters")
        self.capture = cv2.VideoCapture(_parse_camera_device(device))
        if not self.capture.isOpened():
            raise RuntimeError(f"Cannot open {name} camera: {device}")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.capture.set(cv2.CAP_PROP_FPS, float(fps))
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._timestamp = 0.0
        self._error: BaseException | None = None
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, name=f"camera-{name}", daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        failures = 0
        while self._running:
            ok, frame = self.capture.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 30:
                    self._error = RuntimeError(f"{self.name} camera failed to read 30 consecutive frames")
                    return
                time.sleep(0.01)
                continue
            failures = 0
            try:
                rgb = _transform_frame(
                    frame,
                    width=self.width,
                    height=self.height,
                    rotate=self.rotate,
                    flip_horizontal=self.flip_horizontal,
                    flip_vertical=self.flip_vertical,
                )
            except BaseException as exc:
                self._error = exc
                return
            with self._lock:
                self._frame = np.ascontiguousarray(rgb)
                self._timestamp = time.monotonic()

    def wait(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._error is not None:
                raise RuntimeError(f"{self.name} camera worker failed") from self._error
            with self._lock:
                if self._frame is not None:
                    return
            time.sleep(0.01)
        raise TimeoutError(f"No frame from {self.name} camera within {timeout:.1f}s")

    def latest_with_timestamp(self, max_age: float) -> tuple[np.ndarray, float]:
        if self._error is not None:
            raise RuntimeError(f"{self.name} camera worker failed") from self._error
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            timestamp = self._timestamp
        if frame is None:
            raise RuntimeError(f"{self.name} camera has no frame")
        age = time.monotonic() - timestamp
        if max_age > 0 and age > max_age:
            raise RuntimeError(f"{self.name} camera frame is stale: {age:.3f}s")
        return frame, timestamp

    def latest(self, max_age: float) -> np.ndarray:
        frame, _ = self.latest_with_timestamp(max_age)
        return frame

    def close(self) -> None:
        self._running = False
        self.capture.release()
        self._thread.join(timeout=2.0)


def dex1_real_to_sim(real_q: float) -> float:
    open_ratio = float(np.clip(real_q / DEX1_REAL_RANGE, 0.0, 1.0))
    return DEX1_SIM_CLOSE + open_ratio * (DEX1_SIM_OPEN - DEX1_SIM_CLOSE)


def dex1_sim_to_closed_ratio(sim_q: float) -> float:
    denominator = DEX1_SIM_OPEN - DEX1_SIM_CLOSE
    return float(np.clip((DEX1_SIM_OPEN - sim_q) / denominator, 0.0, 1.0))


def limit_sdk_position_command(
    target: np.ndarray,
    previous: np.ndarray,
    measured: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_delta: float,
    max_lead: float,
) -> np.ndarray:
    arrays = [np.asarray(value, dtype=np.float64).reshape(ARM_DOF) for value in (target, previous, measured)]
    if not all(np.all(np.isfinite(value)) for value in arrays):
        raise RuntimeError("Non-finite R1Arm target/command/feedback")
    target, previous, measured = arrays
    # Same constraint priority as the current r1arm_teleop controller: joint
    # limits and per-cycle speed are hard bounds. Apply measured-position lead
    # where feasible; never jump beyond slew bounds to satisfy a stale lead.
    slew_lower = np.maximum(lower, previous - abs(max_delta))
    slew_upper = np.minimum(upper, previous + abs(max_delta))
    feasible_lower = np.maximum(slew_lower, measured - abs(max_lead))
    feasible_upper = np.minimum(slew_upper, measured + abs(max_lead))
    feasible = feasible_lower <= feasible_upper
    command = np.clip(target, slew_lower, slew_upper)
    command[feasible] = np.clip(target[feasible], feasible_lower[feasible], feasible_upper[feasible])
    return np.clip(command, lower, upper)


class JointTrajectory:
    """Current r1arm_teleop q/v/a follower, applied to ACT joint targets.

    Mirrors R1ArmTeleopControllerBase._trajectory_step without XR/IK imports.
    Velocity and acceleration take priority if the jerk interval is infeasible.
    """

    def __init__(self, initial, lower, upper, *, speed, acceleration, jerk, position_gain, velocity_gain):
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        self.q = np.asarray(initial, dtype=float).reshape(ARM_DOF).copy()
        self.v, self.a = np.zeros(ARM_DOF), np.zeros(ARM_DOF)
        self.speed, self.acceleration, self.jerk = speed, acceleration, jerk
        self.position_gain, self.velocity_gain = position_gain, velocity_gain

    def step(self, target, dt):
        target = np.asarray(target, dtype=float).reshape(ARM_DOF)
        if not np.isfinite(target).all() or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Trajectory target and positive dt must be finite")
        dt = float(np.clip(dt, 1e-4, .1))
        for k in range(ARM_DOF):
            error = target[k] - self.q[k]
            if abs(error) <= 1e-8 and abs(self.v[k]) <= 1e-4:
                self.q[k], self.v[k], self.a[k] = target[k], 0., 0.
                continue
            desired = np.clip(self.position_gain * error - self.velocity_gain * self.v[k],
                              -self.acceleration, self.acceleration)
            lower = max(-self.acceleration, (-self.speed - self.v[k]) / dt)
            upper = min(self.acceleration, (self.speed - self.v[k]) / dt)
            smooth_lower = max(lower, self.a[k] - self.jerk * dt)
            smooth_upper = min(upper, self.a[k] + self.jerk * dt)
            self.a[k] = np.clip(desired, smooth_lower, smooth_upper) if smooth_lower <= smooth_upper else np.clip(desired, lower, upper)
            velocity = self.v[k] + self.a[k] * dt
            self.q[k] += .5 * (self.v[k] + velocity) * dt
            self.v[k] = velocity
        bounded = np.clip(self.q, self.lower, self.upper)
        projected = np.abs(bounded - self.q) > 1e-8
        self.q = bounded
        self.v[projected], self.a[projected] = 0., 0.
        return self.q.copy()


class GravityFeedforward:
    """Compute gravity at the issued pose using the same URDF as teleop."""

    def __init__(self, urdf, sdk, torque_limit):
        import pinocchio as pin
        self.pin, self.sdk, self.torque_limit = pin, sdk, torque_limit
        urdf = Path(urdf).expanduser().resolve()
        if not urdf.is_file():
            raise FileNotFoundError(f"Gravity URDF not found: {urdf}")
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        self.q_indices, self.v_indices = [], []
        for name in JOINT_NAMES[:ARM_DOF]:
            if not self.model.existJointName(name):
                raise ValueError(f"Gravity URDF is missing joint {name}")
            joint = self.model.joints[self.model.getJointId(name)]
            if (joint.nq, joint.nv) != (1, 1):
                raise ValueError(f"Gravity joint {name} must have one position/velocity DOF")
            self.q_indices.append(joint.idx_q)
            self.v_indices.append(joint.idx_v)
        self.urdf = urdf

    def __call__(self, command_sdk):
        q = np.zeros(self.model.nq)
        q[self.q_indices] = self.sdk.sdk_to_model_q(command_sdk)
        gravity = np.asarray(self.pin.computeGeneralizedGravity(self.model, self.data, q))[self.v_indices]
        torque = self.sdk.model_to_sdk_q(gravity)
        if not np.isfinite(torque).all():
            raise RuntimeError("Gravity model returned non-finite torque")
        return np.clip(torque, -self.torque_limit, self.torque_limit)


class LeftArmBus:
    """Use the calibrated left J2/J4/J6 signs from the dual-arm recorder."""

    def __init__(self, bus, signs, *, j7_turn_offset=0.):
        self.bus, self.signs = bus, np.asarray(signs, dtype=float)
        self.position_offset = np.zeros(7)
        self.position_offset[6] = j7_turn_offset

    def __getattr__(self, name):
        return getattr(self.bus, name)

    def read_state(self):
        state = self.bus.read_state()
        return replace(state, q=state.q * self.signs + self.position_offset, dq=state.dq * self.signs,
                       tau_est=state.tau_est * self.signs)

    def command_position(self, q, kp, kd, dq=None, tau=None):
        return self.bus.command_position(
            (np.asarray(q) - self.position_offset) * self.signs, kp, kd,
            dq=None if dq is None else np.asarray(dq) * self.signs,
            tau=None if tau is None else np.asarray(tau) * self.signs,
        )


class R1ArmHardware:
    def __init__(
        self,
        modules: R1ArmModules,
        layout: SdkLayout,
        args: argparse.Namespace,
        *,
        execute: bool,
        run_log: RunLog | None = None,
    ) -> None:
        self.sdk = modules.sdk
        self.config = modules.config
        self.execute = execute
        self.args = args
        self.run_log = run_log
        self.bus = None
        self.dex1 = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._state = None
        self._target_model: np.ndarray | None = None
        self._target_updated = 0.0
        self._target_context: tuple[int | None, int | None] = (None, None)
        self._command_sdk: np.ndarray | None = None
        self._last_gripper_target = DEX1_SIM_OPEN

        model_lower = np.array([self.config.ARM_LIMITS[name][0] for name in self.config.ARM_JOINTS])
        model_upper = np.array([self.config.ARM_LIMITS[name][1] for name in self.config.ARM_JOINTS])
        sdk_a = self.sdk.model_to_sdk_q(model_lower)
        sdk_b = self.sdk.model_to_sdk_q(model_upper)
        self.sdk_lower = np.minimum(sdk_a, sdk_b)
        self.sdk_upper = np.maximum(sdk_a, sdk_b)
        self.model_lower, self.model_upper = model_lower, model_upper
        self._trajectory = None
        self._last_command_time = None
        self._gravity = None
        # Match the specified opensource dual/ArmController startup corridor.
        self._home_recovery = getattr(args, "home_recovery", False) and not args.skip_home
        self._home_recovery_bounds = None
        self._home_recovery_started = None

        try:
            if args.gravity_ff:
                default_urdf = (self.config.DEFAULT_LEFT_URDF_PATH
                                if getattr(args, 'arm_side', 'right') == 'left'
                                and getattr(args, 'left_j3_convention', 'sdk') == 'mirrored'
                                else self.config.DEFAULT_URDF_PATH)
                self._gravity = GravityFeedforward(
                    args.urdf or default_urdf, self.sdk, args.tau_clip,
                )
            self.bus = self.sdk.R1ArmSdkBus(layout.bridge)
            if getattr(args, "arm_side", "right") == "left":
                signs = np.ones(7)
                if getattr(args, 'left_j3_convention', 'sdk') == 'mirrored':
                    signs[2] = -1.
                for index, convention, flipped in ((1, "j2", "mirrored"), (3, "j4", "model"), (5, "j6", "mirrored")):
                    if getattr(args, f"left_{convention}_convention") == flipped:
                        signs[index] = -1.
                self.bus = LeftArmBus(self.bus, signs,
                                      j7_turn_offset=getattr(args, "left_j7_turn_offset", 0.))
            if modules.dex1 is None:
                raise RuntimeError("Dex1 DDS module was not loaded")
            # Establish DDS feedback before putting the arm in FOC hold. This avoids
            # pausing the arm command loop during a potentially long DDS wait.
            dex1_options = {}
            if 'align_encoder_turn' in inspect.signature(modules.dex1.Dex1Single).parameters:
                dex1_options['align_encoder_turn'] = True
            self.dex1 = modules.dex1.Dex1Single(
                side=getattr(args, "dex1_side", "right"),
                interface=args.dds_interface,
                domain=args.dds_domain,
                grip_torque_limit=args.grip_torque_limit,
                feedback_timeout=args.feedback_timeout,
                **dex1_options,
            )
            dex_record = self.dex1.get_record_data()
            self._last_gripper_target = dex1_real_to_sim(
                self._checked_gripper_ratio(dex_record) * DEX1_REAL_RANGE
            )

            self.bus.open(args.port, args.baud, layout.calibration)
            state = self._wait_for_feedback()
            self._validate_state(state, require_foc=False)
            self._command_sdk = np.asarray(state.q, dtype=np.float64).copy()
            self._target_model = self.sdk.sdk_to_model_q(state.q)
            print(
                "All joints reporting; measured model q = "
                f"{np.array2string(self._target_model, precision=3)}"
            )
            state = self._enable_hold()
            self._state = state
            print("FOC hold enabled on measured startup pose")
            if not args.skip_home:
                self._move_to_arm_init()
            self._trajectory = self._make_trajectory(
                self.sdk.sdk_to_model_q(self._command_sdk), args.max_joint_speed,
            )
            self._last_command_time = None
        except BaseException:
            self.close()
            raise

    def _validate_state(self, state: Any, *, require_foc: bool) -> None:
        side = getattr(self.args, "arm_side", "right")
        if not np.all(state.ready):
            raise RuntimeError(f"Missing R1Arm feedback: {np.flatnonzero(~state.ready).tolist()}")
        if np.any(getattr(state, "timeout", False)):
            raise RuntimeError(f"{side} R1Arm motor feedback timeout")
        if not all(np.all(np.isfinite(value)) for value in (state.q, state.dq, getattr(state, "tau_est", 0.))):
            raise RuntimeError("R1Arm position/velocity feedback contains NaN/Inf")
        faults = np.flatnonzero(state.error_code != 0)
        if faults.size:
            detail = ", ".join(
                f"J{i + 1}=0x{int(state.error_code[i]):x}" for i in faults
            )
            raise RuntimeError(f"R1Arm motor fault: {detail}")
        if require_foc and np.any(state.mode != 1):
            raise RuntimeError(f"R1Arm left FOC mode: {np.flatnonzero(state.mode != 1).tolist()}")
        model_q = self.sdk.sdk_to_model_q(state.q)
        if getattr(self, "_home_recovery", False):
            if self._home_recovery_bounds is None:
                excess = max(float(np.max(self.model_lower - model_q)),
                             float(np.max(model_q - self.model_upper)), 0.)
                if excess > .25:
                    raise RuntimeError(f"{side}: startup exceeds home recovery margin 0.25 rad; model q={model_q}")
                self._home_recovery_bounds = (np.minimum(self.model_lower, model_q),
                                              np.maximum(self.model_upper, model_q))
                self._home_recovery_started = time.monotonic()
                if excess > 0:
                    print(f"[{side}] bounded home recovery: startup excess={excess:.4f} rad (maximum 0.25)", flush=True)
            lower, upper = self._home_recovery_bounds
            if np.any(model_q < lower - .02) or np.any(model_q > upper + .02):
                raise RuntimeError(f"{side}: feedback left bounded startup recovery corridor; model q={model_q}")
            if time.monotonic() - self._home_recovery_started > 30.:
                raise TimeoutError(f"{side}: startup home recovery timed out after 30 seconds")
            return
        tolerance = 0.10
        model_lower = np.array([self.config.ARM_LIMITS[name][0] for name in self.config.ARM_JOINTS])
        model_upper = np.array([self.config.ARM_LIMITS[name][1] for name in self.config.ARM_JOINTS])
        invalid = np.flatnonzero(
            (model_q < model_lower - tolerance) | (model_q > model_upper + tolerance)
        )
        if invalid.size:
            raise RuntimeError(
                f"{side} R1Arm feedback violates URDF limits; check calibration/axis conventions: "
                + ", ".join(f"J{i + 1}={model_q[i]:+.3f}" for i in invalid)
            )

    def _wait_for_feedback(self) -> Any:
        deadline = time.monotonic() + self.args.feedback_timeout
        while time.monotonic() < deadline:
            self._publish_gripper_target()
            self.bus.probe_once()
            time.sleep(1.0 / self.args.arm_rate)
            state = self.bus.read_state()
            if np.all(state.ready):
                return state
        state = self.bus.read_state()
        raise TimeoutError(
            f"No complete arm feedback within {self.args.feedback_timeout:.1f}s; "
            f"missing={np.flatnonzero(~state.ready).tolist()}"
        )

    def _enable_hold(self) -> Any:
        """Drive measured pose until all joints report FOC mode==1.

        Home recovery holds the initial measured target, as in the reference
        teleop. Other callers retain the measured-pose reseeding behavior.
        """
        assert self._command_sdk is not None
        period = 1.0 / self.args.arm_rate
        deadline = time.monotonic() + self.args.foc_timeout
        last_log = 0.0
        print(
            f"Enabling FOC hold (timeout={self.args.foc_timeout:.1f}s, "
            f"kp={self.args.kp}, kd={self.args.kd}); support the arm...",
            flush=True,
        )
        while time.monotonic() < deadline:
            tick = time.monotonic()
            # Hold whatever the motors currently report (teleop/goto style).
            state = self.bus.read_state()
            self._validate_state(state, require_foc=False)
            self._publish_gripper_target()
            if self._home_recovery_bounds is None:
                self._command_sdk = np.asarray(state.q, dtype=np.float64).copy()
            self._send_command(self._command_sdk, period)
            time.sleep(period)
            state = self.bus.read_state()
            self._validate_state(state, require_foc=False)
            if np.all(state.mode == 1):
                if self._home_recovery_bounds is None:
                    self._command_sdk = np.asarray(state.q, dtype=np.float64).copy()
                self._target_model = self.sdk.sdk_to_model_q(self._command_sdk)
                return state
            if tick - last_log >= 0.5:
                print(
                    f"  waiting FOC... mode={state.mode.tolist()} "
                    f"ready={state.ready.tolist()} "
                    f"err={state.error_code.tolist()}",
                    flush=True,
                )
                last_log = tick
        state = self.bus.read_state()
        stopped = np.flatnonzero(state.mode != 1).tolist()
        raise TimeoutError(
            f"R1Arm joints did not enter FOC within {self.args.foc_timeout:.1f}s; "
            f"not_foc={stopped}, mode={state.mode.tolist()}, "
            f"error_code={state.error_code.tolist()}. "
            "Check e-stop/power, kill leftover deploy processes, then retry "
            "with --foc-timeout 5."
        )

    def _make_trajectory(self, initial, speed):
        bounds = getattr(self, "_home_recovery_bounds", None)
        lower, upper = bounds if bounds is not None else (self.model_lower, self.model_upper)
        return JointTrajectory(
            initial, lower, upper, speed=speed,
            acceleration=self.args.trajectory_max_acceleration,
            jerk=self.args.trajectory_max_jerk,
            position_gain=self.args.trajectory_position_gain,
            velocity_gain=self.args.trajectory_velocity_gain,
        )

    def _send_command(self, command, dt):
        # Match baseline teleop: MIT damping acts only on measured velocity.
        velocity = np.zeros(ARM_DOF)
        torque = self._gravity(command) if self._gravity is not None else None
        try:
            self.bus.command_position(command, self.args.kp, self.args.kd, dq=velocity, tau=torque)
        except RuntimeError as exc:
            if not str(exc).startswith("R1Arm command cycle missing fresh feedback from "):
                raise
            # A single 5 ms serial reply timeout can occur on both USB buses;
            # retry the identical bounded command once and still require fresh feedback.
            if self.run_log is not None:
                self.run_log.record("events", event="arm_feedback_retry",
                                    arm_side=getattr(self.args, "arm_side", "right"), message=str(exc))
            self.bus.command_position(command, self.args.kp, self.args.kd, dq=velocity, tau=torque)
        self._command_sdk = command.copy()
        bounds = getattr(self, "_home_recovery_bounds", None)
        if bounds is not None:
            model_q = self.sdk.sdk_to_model_q(command)
            # Contract after each issued command; never extend the startup corridor.
            self._home_recovery_bounds = (
                np.maximum(bounds[0], np.minimum(self.model_lower, model_q)),
                np.minimum(bounds[1], np.maximum(self.model_upper, model_q)),
            )
        return velocity, torque

    def _checked_gripper_ratio(self, record):
        side = getattr(self.args, "arm_side", "right")
        if not record.get("feedback_valid", True):
            raise RuntimeError(f"{side} Dex1 feedback is missing/stale")
        ratio = float(record["hand_state"][0])
        if not np.isfinite(ratio):
            raise RuntimeError(f"{side} Dex1 feedback contains NaN/Inf")
        # Match the teleoperation Dex1 client: encoder readings beyond the
        # configured interval are saturated to the nearest endpoint.
        return float(np.clip(ratio, 0.0, 1.0))

    def _publish_gripper_target(self):
        # The Dex1 serial service brakes after 1s without DDS commands.
        record = self.dex1.get_record_data()
        self._checked_gripper_ratio(record)
        self.dex1.set_closed_ratio(dex1_sim_to_closed_ratio(self._last_gripper_target))
        record = self.dex1.get_record_data()
        if record.get("command_publish_ok") is False:
            raise RuntimeError(f"{getattr(self.args, 'arm_side', 'right')} Dex1 command publication failed")
        return record

    def _advance_command(self, trajectory, target_model, state, dt, *, shape=True):
        lower, upper = self.sdk_lower, self.sdk_upper
        bounds = getattr(self, "_home_recovery_bounds", None)
        if bounds is not None:
            trajectory.lower, trajectory.upper = bounds
            a, b = (self.sdk.model_to_sdk_q(value) for value in bounds)
            lower, upper = np.minimum(a, b), np.maximum(a, b)
        purpose_model = trajectory.step(target_model, dt) if shape else target_model.copy()
        command = limit_sdk_position_command(
            self.sdk.model_to_sdk_q(purpose_model), self._command_sdk, state.q,
            lower, upper,
            max_delta=trajectory.speed * dt, max_lead=self.args.max_command_lead,
        )
        velocity, torque = self._send_command(command, dt)
        return purpose_model, command, velocity, torque

    def _move_to_arm_init(self) -> None:
        """Home with the same q/v/a follower and measured settling as new teleop."""
        target = np.asarray(self.config.ARM_INIT, dtype=float).reshape(ARM_DOF)
        if not np.isfinite(target).all() or np.any(target < self.model_lower) or np.any(target > self.model_upper):
            raise ValueError(f"ARM_INIT outside joint limits: {target}")
        trajectory = self._make_trajectory(
            self.sdk.sdk_to_model_q(self._command_sdk), self.args.home_joint_speed,
        )
        self._last_gripper_target = DEX1_SIM_OPEN
        self._publish_gripper_target()
        period = 1. / self.args.arm_rate
        deadline = time.monotonic() + self.args.home_timeout
        settled, last_tick, last_log = 0, None, 0.
        settle_needed = max(1, int(np.ceil(.1 * self.args.arm_rate)))
        side = getattr(self.args, "arm_side", "right")
        print(f"[{side}] Homing with q/v/a follower, gravity_ff={self._gravity is not None}, "
              f"measured tolerance={self.args.home_tolerance:g} rad; target={target}", flush=True)
        while time.monotonic() < deadline:
            tick = time.monotonic()
            dt = period if last_tick is None else float(np.clip(tick - last_tick, 1e-4, .1))
            last_tick = tick
            state = self.bus.read_state()
            self._validate_state(state, require_foc=True)
            gripper = self._publish_gripper_target()
            purpose, command, velocity, torque = self._advance_command(trajectory, target, state, dt)
            # Read after command_position's bus step, so settling uses its feedback.
            state = self.bus.read_state()
            self._validate_state(state, require_foc=True)
            self._state = state
            measured = self.sdk.sdk_to_model_q(state.q)
            error = float(np.max(np.abs(measured - target)))
            speed = float(np.max(np.abs(state.dq)))
            command_settled = (np.max(np.abs(trajectory.q - target)) < 1e-3
                               and np.max(np.abs(trajectory.v)) < .02
                               and np.max(np.abs(trajectory.a)) < .1)
            in_limits = all(np.all(q >= self.model_lower) and np.all(q <= self.model_upper)
                            for q in (measured, self.sdk.sdk_to_model_q(command), trajectory.q))
            settled = settled + 1 if (command_settled and in_limits and error <= self.args.home_tolerance
                                     and speed < self.args.home_velocity_tolerance) else 0
            if self.run_log is not None:
                self.run_log.record(
                    "control", arm_side=getattr(self.args, "arm_side", "right"), control_mode="home", tick_started=tick,
                    measured_sdk=state.q, measured_model=measured,
                    target_model=target, purpose_model=purpose,
                    command_sdk=command, command_model=self.sdk.sdk_to_model_q(command),
                    command_velocity_sdk=velocity, gravity_torque_sdk=torque,
                    gripper_command_model=self._last_gripper_target, gripper_feedback=gripper,
                    settled_cycles=settled,
                )
            if tick - last_log >= 1.:
                print(f"  [{side}] homing: measured_error={error:.4f} rad speed={speed:.4f} rad/s "
                      f"settled={settled}/{settle_needed} gripper_open_ratio={gripper['hand_state'][0]:.3f}", flush=True)
                last_log = tick
            if settled >= settle_needed:
                self._home_recovery = False
                self._home_recovery_bounds = None
                self._validate_state(state, require_foc=True)
                self._target_model = target.copy()
                self._target_updated = time.monotonic()
                print(f"[{side}] ARM_INIT reached; measured arm settled; normal URDF checks restored", flush=True)
                return
            time.sleep(max(0., period - (time.monotonic() - tick)))
        raise TimeoutError(f"Home did not settle within {self.args.home_timeout:g}s; "
                           "no gravity-sag plateau acceptance in the new controller")

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._control_loop, name="r1arm-hold", daemon=True)
        self._thread.start()

    def _control_loop(self) -> None:
        period = 1.0 / self.args.arm_rate
        try:
            while self._running:
                tick = time.monotonic()
                state = self.bus.read_state()
                self._validate_state(state, require_foc=True)
                gripper = self._publish_gripper_target()
                with self._lock:
                    if (self._target_updated and
                            tick - self._target_updated > getattr(self.args, 'action_timeout', .5)):
                        # Latch the last issued pose once; do not chase measured sag.
                        self._target_model = self.sdk.sdk_to_model_q(self._command_sdk).copy()
                        self._target_updated = 0.
                        self._target_context = (None, None)
                    # Always track the last commanded target. Never retarget to
                    # measured pose on timeout — that chases gravity and the arm drops.
                    if self._target_model is None:
                        target_model = self.sdk.sdk_to_model_q(state.q)
                    else:
                        target_model = self._target_model.copy()
                    chunk_id, chunk_step = self._target_context
                    target_updated = self._target_updated
                target_sdk = self.sdk.model_to_sdk_q(target_model)
                dt = period if self._last_command_time is None else float(
                    np.clip(tick - self._last_command_time, 1e-4, .1)
                )
                purpose_model, command_sdk, velocity, torque = self._advance_command(
                    self._trajectory, target_model, state, dt,
                    shape=getattr(self.args, 'shape_policy_actions', True),
                )
                self._last_command_time = tick
                with self._lock:
                    self._command_sdk = command_sdk
                    self._state = state
                if self.run_log is not None:
                    self.run_log.record(
                        "control", arm_side=getattr(self.args, "arm_side", "right"), tick_started=tick, chunk_id=chunk_id, chunk_step=chunk_step,
                        measured_sdk=state.q, measured_model=self.sdk.sdk_to_model_q(state.q),
                        velocity_sdk=state.dq, estimated_torque=state.tau_est,
                        feedback_timeout=state.timeout, target_model=target_model, target_sdk=target_sdk,
                        command_sdk=command_sdk, command_model=self.sdk.sdk_to_model_q(command_sdk),
                        controller="teleop_v2", command_dt=dt,
                        purpose_model=purpose_model,
                        purpose_velocity=self._trajectory.v if getattr(self.args, 'shape_policy_actions', True) else None,
                        purpose_acceleration=self._trajectory.a if getattr(self.args, 'shape_policy_actions', True) else None,
                        command_velocity_sdk=velocity, gravity_torque_sdk=torque,
                        gripper_command_model=self._last_gripper_target, gripper_feedback=gripper,
                        feedback_count=getattr(state, "feedback_count", None),
                        missed_response_count=getattr(state, "missed_response_count", None),
                        last_step_feedback=getattr(state, "last_step_feedback", None),
                        limit_delta_sdk=command_sdk - target_sdk,
                        mode=state.mode, error_code=state.error_code, ready=state.ready,
                        target_age=time.monotonic() - target_updated if target_updated else None,
                        control_work_seconds=time.monotonic() - tick,
                    )
                remaining = period - (time.monotonic() - tick)
                if remaining > 0:
                    time.sleep(remaining)
        except BaseException as exc:
            self._error = exc
            self._running = False
            if self.run_log is not None:
                self.run_log.record("events", event="motor_worker_error", arm_side=getattr(self.args, "arm_side", "right"), message=str(exc))

    def observation(self) -> np.ndarray:
        if self._error is not None:
            raise RuntimeError("R1Arm control worker failed") from self._error
        with self._lock:
            state = self._state
        if state is None:
            raise RuntimeError("R1Arm has no feedback")
        arm_model = self.sdk.sdk_to_model_q(state.q)
        record = self.dex1.get_record_data()
        gripper_real = self._checked_gripper_ratio(record) * DEX1_REAL_RANGE
        return np.hstack([arm_model, dex1_real_to_sim(gripper_real)])

    def set_policy_target(
        self, action: np.ndarray, *, chunk_id: int | None = None, chunk_step: int | None = None
    ) -> None:
        action = np.asarray(action, dtype=np.float64).reshape(ACTION_DOF)
        if not np.all(np.isfinite(action)):
            raise RuntimeError("Refusing non-finite policy target")
        if not self.execute:
            return
        with self._lock:
            self._target_model = action[:ARM_DOF].copy()
            self._target_updated = time.monotonic()
            self._target_context = (chunk_id, chunk_step)
            max_delta = self.args.max_gripper_speed / self.args.frequency
            self._last_gripper_target += float(
                np.clip(action[-1] - self._last_gripper_target, -max_delta, max_delta)
            )
        if not self._running:
            self._publish_gripper_target()

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.dex1 is not None:
            try:
                self.dex1.stop()
            except Exception as exc:
                print(f"Warning: Dex1 shutdown failed: {exc}", file=sys.stderr)
            self.dex1 = None
        if self.bus is not None:
            try:
                if self.bus.is_open:
                    deadline = time.monotonic() + 0.5
                    while time.monotonic() < deadline:
                        self.bus.stop()
                        time.sleep(1.0 / max(self.args.arm_rate, 1.0))
            except Exception as exc:
                print(f"Warning: R1Arm stop failed: {exc}", file=sys.stderr)
            finally:
                self.bus.close()


def _camera_kwargs(args: argparse.Namespace, prefix: str) -> dict[str, Any]:
    return {
        "width": args.camera_width,
        "height": args.camera_height,
        "fps": args.camera_fps,
        "fourcc": args.camera_fourcc,
        "rotate": getattr(args, f"{prefix}_rotate"),
        "flip_horizontal": getattr(args, f"{prefix}_flip_horizontal"),
        "flip_vertical": getattr(args, f"{prefix}_flip_vertical"),
    }


def _print_contract(policy: Any, layout: SdkLayout, args: argparse.Namespace) -> None:
    print("R1Arm ACT deployment contract OK")
    print(f"  checkpoint: {policy.checkpoint}")
    print(f"  state/action order: {getattr(policy, 'joint_names', JOINT_NAMES)}")
    print(f"  cameras: {getattr(policy, 'image_keys', IMAGE_KEYS)}, RGB 480x640")
    print(
        f"  control={args.frequency:.0f} Hz (policy) / arm-rate={args.arm_rate:.0f} Hz  "
        f"chunk={policy.policy.config.chunk_size} pred, "
        f"execute first {args.execute_chunk_steps} ticks"
    )
    print(f"  SDK root: {layout.root}")
    print(f"  bridge: {layout.bridge}")
    print(f"  calibration: {layout.calibration}")
    print(f"  controller: teleop_v2 q/v/a follower; kp/kd={args.kp:g}/{args.kd:g}; "
          f"dq_target=0 (MIT damping) gravity_ff={args.gravity_ff} tau_clip={args.tau_clip:g} Nm")
    print(f"  trajectory: position_gain={args.trajectory_position_gain:g} "
          f"velocity_gain={args.trajectory_velocity_gain:g} "
          f"acceleration={args.trajectory_max_acceleration:g} jerk={args.trajectory_max_jerk:g}")
    print(f"  device={policy.device}, precision={args.precision}")
    print(f"  action min={np.array2string(policy.action_lower, precision=4)}")
    print(f"  action max={np.array2string(policy.action_upper, precision=4)}")


def confirm_hardware(args: argparse.Namespace, layout: SdkLayout) -> None:
    word = "MOVE" if args.mode == "execute" else "HOLD"
    print("\nREAL R1ARM HARDWARE WILL BE ENABLED")
    print(f"  mode: {args.mode}")
    print(f"  serial: {args.port} @ {args.baud}")
    print(f"  calibration: {layout.calibration}")
    print(f"  gains: kp={args.kp}, kd={args.kd}")
    print(
        f"  arm speed/lead: {args.max_joint_speed} rad/s / {args.max_command_lead} rad  "
        f"loops: policy={args.frequency:.0f} Hz arm={args.arm_rate:.0f} Hz"
    )
    print(f"  Dex1 DDS: side={getattr(args, 'dex1_side', 'right')}, domain={args.dds_domain}, interface={args.dds_interface or '<default>'}")
    if args.skip_home:
        print("  home: SKIPPED (holding measured startup pose)")
    else:
        config = _load_file_module(
            "_r1arm_confirm_config", layout.teleop_root / "robot/r1arm_config.py"
        )
        target = np.asarray(config.ARM_INIT, dtype=float).reshape(ARM_DOF)
        print(
            f"  home: soft-move to teleop ARM_INIT model {target.tolist()} "
            f"at {args.home_joint_speed} rad/s "
            f"(tol={args.home_tolerance} rad, timeout={args.home_timeout}s)"
        )
        if getattr(args, "home_recovery", False):
            print("  startup home recovery: max excess 0.25 rad; bounded corridor +/-0.02 rad; max 30s")
    print("Keep the emergency stop reachable and support the arm during shutdown.")
    if not args.no_confirm and input(f"Type {word} to continue: ").strip() != word:
        raise SystemExit("Cancelled; hardware was not opened")
