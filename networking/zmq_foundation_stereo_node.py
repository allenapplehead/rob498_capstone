#!/usr/bin/env python3
"""
zmq_foundation_stereo_node.py
==============================
Laptop-side bridge: receives stereo frames from the drone over ZMQ, runs
FastFoundationStereo learned disparity, then publishes results as ROS2 topics
for the rest of the laptop pipeline (yolo_zmq_detector, pc_to_voxel, etc.).

Published topics:
    /camera/left/image_rect   (sensor_msgs/Image, bgr8)
    /stereo/depth             (sensor_msgs/Image, 32FC1, metres)
    /stereo/points            (sensor_msgs/PointCloud2)
    /camera/pose/sample       (nav_msgs/Odometry)

Usage (PyTorch):
    python3 zmq_foundation_stereo_node.py \
        --host <drone_ip> \
        --backend pytorch \
        --model-dir <path/to/model_best_bp2_serialize.pth>

Usage (TensorRT):
    python3 zmq_foundation_stereo_node.py \
        --host <drone_ip> \
        --backend tensorrt \
        --trt-engine-dir /home/kqu/capstone/foundation_stereo_ros/onnx_23-36-37_iter8/ \
        --trt-cfg-file   /home/kqu/capstone/foundation_stereo_ros/onnx_23-36-37_iter8/onnx.yaml
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import msgpack
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header
import zmq

# ---------------------------------------------------------------------------
# Make foundation_stereo_ros importable (sibling directory)
# ---------------------------------------------------------------------------
_HERE    = os.path.dirname(os.path.abspath(__file__))
_FS_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "foundation_stereo_ros"))
if _FS_ROOT not in sys.path:
    sys.path.insert(0, _FS_ROOT)

# yolo_3d_core lives next to this file
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from yolo_3d_core import decode_image  # noqa: E402  JPEG bytes → BGR ndarray

# ---------------------------------------------------------------------------
# T265 camera intrinsics — half-res rectified (424 × 400 px)
# Values must match yolo_3d_core.py constants exactly.
# Do NOT use foundation_stereo_ros/K.txt — it contains placeholder values.
# ---------------------------------------------------------------------------
T265_FX: float = 1144.0
T265_FY: float = 1144.0
T265_CX: float = 414.698791503906 / 2.0   # ≈ 207.35
T265_CY: float = 405.671203613281 / 2.0   # ≈ 202.84
T265_BASELINE: float = 0.064378            # metres

_K_T265 = np.array(
    [[T265_FX, 0.0, T265_CX],
     [0.0, T265_FY, T265_CY],
     [0.0, 0.0,     1.0    ]],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Helper: JPEG bytes → RGB ndarray (as expected by Foundation Stereo)
# ---------------------------------------------------------------------------

def _jpeg_to_rgb(data: bytes) -> np.ndarray:
    bgr = decode_image(data)
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Helper: build a ROS2 Image message from a numpy array (no cv_bridge)
# ---------------------------------------------------------------------------

def _np_to_image_msg(arr: np.ndarray, stamp, frame_id: str, encoding: str) -> Image:
    msg = Image()
    msg.header.stamp    = stamp
    msg.header.frame_id = frame_id
    msg.height = arr.shape[0]
    msg.width  = arr.shape[1]
    msg.encoding = encoding
    msg.is_bigendian = False
    if encoding == "bgr8":
        msg.step = arr.shape[1] * 3
        msg.data = arr.astype(np.uint8).tobytes()
    elif encoding == "32fc1":
        msg.step = arr.shape[1] * 4
        msg.data = arr.astype(np.float32).tobytes()
    else:
        raise ValueError(f"Unsupported encoding: {encoding}")
    return msg


# ---------------------------------------------------------------------------
# Main node class (loaded lazily so imports happen after sys.path is set)
# ---------------------------------------------------------------------------

class ZmqFoundationStereoNode:
    """
    Not a rclpy.Node subclass — uses the simple publish-loop pattern
    (same as yolo_zmq_detector.py) to avoid threading complexity.
    """

    def __init__(
        self,
        zmq_host: str,
        zmq_port: int,
        backend: str,
        model_dir: str,
        trt_engine_dir: str,
        trt_cfg_file: str,
        trt_input_height: int,
        trt_input_width: int,
        device: str,
        valid_iters: int,
        max_disp: int,
        hiera: int,
        scale: float,
        remove_invisible: bool,
        zfar: float,
    ) -> None:
        import torch
        import yaml
        from omegaconf import OmegaConf
        from Utils import set_seed

        self.backend         = backend.strip().lower()
        self.device          = device
        self.valid_iters     = valid_iters
        self.max_disp        = max_disp
        self.hiera           = hiera
        self.scale           = scale
        self.remove_invisible = remove_invisible
        self.zfar            = zfar
        self.K_base          = _K_T265
        self.baseline        = T265_BASELINE

        set_seed(0)

        if self.backend == "pytorch":
            from core.utils.utils import InputPadder
            from Utils import AMP_DTYPE
            self.InputPadder = InputPadder
            self.AMP_DTYPE   = AMP_DTYPE

            # Load model config
            cfg_file = os.path.join(os.path.dirname(model_dir), "cfg.yaml")
            if not os.path.isfile(cfg_file):
                raise RuntimeError(f"cfg.yaml not found next to model: {cfg_file}")
            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg_dict = yaml.safe_load(f)
            cfg_dict["valid_iters"] = valid_iters
            cfg_dict["max_disp"]    = max_disp
            cfg_dict["hiera"]       = hiera
            cfg_dict["scale"]       = scale
            self.model_args = OmegaConf.create(cfg_dict)

            if not os.path.isfile(model_dir):
                raise RuntimeError(f"Model file not found: {model_dir}")
            if device == "cuda" and not torch.cuda.is_available():
                print("WARNING: CUDA requested but unavailable; falling back to CPU.")
                self.device = "cpu"

            map_loc = "cpu" if self.device == "cpu" else None
            model = torch.load(model_dir, map_location=map_loc, weights_only=False)
            model.args.valid_iters = valid_iters
            model.args.max_disp    = max_disp
            model = model.cuda() if self.device == "cuda" else model.cpu()
            model.eval()
            self.model = model

            print(
                f"Foundation Stereo [pytorch] loaded | device={self.device} "
                f"valid_iters={valid_iters} max_disp={max_disp}"
            )

        elif self.backend == "tensorrt":
            from core.foundation_stereo import TrtRunner
            self.TrtRunner = TrtRunner

            self.trt_engine_dir   = os.path.expanduser(trt_engine_dir)
            self.trt_cfg_file     = os.path.expanduser(trt_cfg_file)
            self.trt_input_height = trt_input_height
            self.trt_input_width  = trt_input_width

            if not torch.cuda.is_available():
                raise RuntimeError("TensorRT backend requires CUDA.")

            self.trt_args      = self._load_trt_args_from_cfg()
            self.trt_input_size = self._resolve_trt_input_size()
            self.model         = self._load_trt_runner()

            print(
                f"Foundation Stereo [tensorrt] loaded | "
                f"engine={self.trt_engine_dir} | "
                f"input trim={self.trt_input_size[0]}x{self.trt_input_size[1]}"
            )

        else:
            raise RuntimeError(f"Unsupported backend '{backend}'. Use 'pytorch' or 'tensorrt'.")

    # ------------------------------------------------------------------
    # Inference helpers (copied verbatim from stereo_depth_node.py)
    # ------------------------------------------------------------------

    def _prepare_tensors(self, left: np.ndarray, right: np.ndarray):
        import torch
        left_t  = torch.as_tensor(left).float()[None].permute(0, 3, 1, 2)
        right_t = torch.as_tensor(right).float()[None].permute(0, 3, 1, 2)

        if self.device == "cuda":
            left_t  = left_t.cuda(non_blocking=True)
            right_t = right_t.cuda(non_blocking=True)

        padder = self.InputPadder(left_t.shape, divis_by=32, force_square=False)
        left_t, right_t = padder.pad(left_t, right_t)
        return left_t, right_t, padder

    def _infer_disparity(self, left_t, right_t, H: int, W: int, padder) -> np.ndarray:
        use_amp = self.device == "cuda"
        import torch
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=self.AMP_DTYPE):
            if not self.hiera:
                disp = self.model.forward(
                    left_t, right_t,
                    iters=self.valid_iters,
                    test_mode=True,
                    optimize_build_volume="pytorch1",
                )
            else:
                disp = self.model.run_hierachical(
                    left_t, right_t,
                    iters=self.valid_iters,
                    test_mode=True,
                    small_ratio=0.5,
                )

        disp = padder.unpad(disp.float())
        disp = disp.data.cpu().numpy().reshape(H, W).clip(0, None)
        return disp

    def _infer_disparity_pytorch(self, left: np.ndarray, right: np.ndarray):
        if self.scale != 1.0:
            left  = cv2.resize(left,  fx=self.scale, fy=self.scale, dsize=None)
            right = cv2.resize(right, dsize=(left.shape[1], left.shape[0]))

        H, W = left.shape[:2]
        left_t, right_t, padder = self._prepare_tensors(left, right)
        disp = self._infer_disparity(left_t, right_t, H, W, padder)
        return disp, self.scale, self.scale, 0, 0

    # ------------------------------------------------------------------
    # TensorRT helpers (copied verbatim from stereo_depth_node.py)
    # ------------------------------------------------------------------

    def _load_trt_args_from_cfg(self):
        import yaml
        from omegaconf import OmegaConf
        cfg_file = self.trt_cfg_file or os.path.join(
            os.path.dirname(self.trt_engine_dir), "onnx.yaml"
        )
        if not os.path.isfile(cfg_file):
            raise RuntimeError(f"onnx config not found: {cfg_file}")
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f)
        cfg_dict["onnx_dir"] = self.trt_engine_dir
        return OmegaConf.create(cfg_dict)

    def _read_trt_input_size_from_onnx(self, onnx_file: str):
        if not os.path.isfile(onnx_file):
            return None
        try:
            import onnx
        except Exception:
            return None
        try:
            model = onnx.load(onnx_file)
            graph_inputs = list(model.graph.input)
            if not graph_inputs:
                return None
            target = next((i for i in graph_inputs if i.name == "left"), graph_inputs[0])
            dims = target.type.tensor_type.shape.dim
            if len(dims) != 4:
                return None
            h_dim, w_dim = dims[2], dims[3]
            if not h_dim.HasField("dim_value") or not w_dim.HasField("dim_value"):
                return None
            out_h, out_w = int(h_dim.dim_value), int(w_dim.dim_value)
            return (out_h, out_w) if out_h > 0 and out_w > 0 else None
        except Exception:
            return None

    def _resolve_trt_input_size(self):
        if self.trt_input_height > 0 and self.trt_input_width > 0:
            return self.trt_input_height, self.trt_input_width
        if "image_size" in self.trt_args and len(self.trt_args.image_size) == 2:
            h, w = int(self.trt_args.image_size[0]), int(self.trt_args.image_size[1])
            if h > 0 and w > 0:
                return h, w
        if "height" in self.trt_args and "width" in self.trt_args:
            h, w = int(self.trt_args.height), int(self.trt_args.width)
            if h > 0 and w > 0:
                return h, w
        onnx_size = self._read_trt_input_size_from_onnx(
            os.path.join(self.trt_engine_dir, "feature_runner.onnx")
        )
        if onnx_size is not None:
            return onnx_size
        raise RuntimeError(
            "Cannot determine TensorRT static input size. "
            "Set --trt-input-height / --trt-input-width or add image_size to onnx.yaml."
        )

    def _load_trt_runner(self):
        feature_engine = os.path.join(self.trt_engine_dir, "feature_runner.engine")
        post_engine    = os.path.join(self.trt_engine_dir, "post_runner.engine")
        if not os.path.isfile(feature_engine):
            raise RuntimeError(f"Missing TensorRT engine: {feature_engine}")
        if not os.path.isfile(post_engine):
            raise RuntimeError(f"Missing TensorRT engine: {post_engine}")
        return self.TrtRunner(self.trt_args, feature_engine, post_engine)

    def _center_trim_stereo(self, left: np.ndarray, right: np.ndarray, out_h: int, out_w: int):
        in_h, in_w = left.shape[:2]
        if right.shape[:2] != (in_h, in_w):
            raise RuntimeError("Left/right image size mismatch before TensorRT trim")
        if in_h < out_h or in_w < out_w:
            raise RuntimeError(
                f"Input {in_h}x{in_w} smaller than TRT trim size {out_h}x{out_w}."
            )
        y0 = (in_h - out_h) // 2
        x0 = (in_w - out_w) // 2
        return left[y0:y0 + out_h, x0:x0 + out_w], right[y0:y0 + out_h, x0:x0 + out_w], x0, y0

    def _infer_disparity_tensorrt(self, left: np.ndarray, right: np.ndarray):
        import torch
        out_h, out_w = self.trt_input_size
        left, right, crop_x, crop_y = self._center_trim_stereo(left, right, out_h, out_w)
        left_t  = torch.as_tensor(left).cuda().float()[None].permute(0, 3, 1, 2)
        right_t = torch.as_tensor(right).cuda().float()[None].permute(0, 3, 1, 2)
        disp = self.model.forward(left_t, right_t)
        disp = disp.data.cpu().numpy().reshape(out_h, out_w).clip(0, None)
        return disp, 1.0, 1.0, crop_x, crop_y

    # ------------------------------------------------------------------
    # Unified inference dispatch
    # ------------------------------------------------------------------

    def infer(self, left_rgb: np.ndarray, right_rgb: np.ndarray):
        """Run Foundation Stereo on RGB images; return (disp, sx, sy, crop_x, crop_y)."""
        if self.backend == "pytorch":
            return self._infer_disparity_pytorch(left_rgb, right_rgb)
        else:
            return self._infer_disparity_tensorrt(left_rgb, right_rgb)

    def _disparity_to_depth(
        self, disp: np.ndarray,
        sx: float, sy: float, crop_x: int, crop_y: int,
    ) -> np.ndarray:
        if self.remove_invisible:
            yy, xx = np.meshgrid(
                np.arange(disp.shape[0]), np.arange(disp.shape[1]), indexing="ij"
            )
            us_right = xx - disp
            invalid  = us_right < 0
            disp[invalid] = np.inf

        K = self.K_base.copy()
        K[0] *= sx
        K[1] *= sy
        K[0, 2] -= float(crop_x)
        K[1, 2] -= float(crop_y)

        with np.errstate(divide="ignore", invalid="ignore"):
            depth = K[0, 0] * self.baseline / disp

        depth = depth.astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        depth[depth < 0.0]         = 0.0
        return depth

    def _depth_to_pointcloud_msg(
        self, depth: np.ndarray, header,
        sx: float, sy: float, crop_x: int, crop_y: int,
    ) -> PointCloud2:
        H, W = depth.shape
        K = self.K_base.copy()
        K[0] *= sx
        K[1] *= sy
        K[0, 2] -= float(crop_x)
        K[1, 2] -= float(crop_y)

        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])

        yy, xx = np.indices((H, W), dtype=np.float32)
        z = depth.astype(np.float32)

        valid = (z > 0.0) & np.isfinite(z)
        if self.zfar > 0.0:
            valid &= z <= self.zfar

        x = (xx - cx) * z / fx
        y = (yy - cy) * z / fy

        points = np.stack([x[valid], y[valid], z[valid]], axis=1).astype(np.float32)

        fields = [
            PointField(name="x", offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8,  datatype=PointField.FLOAT32, count=1),
        ]

        msg = PointCloud2()
        msg.header      = header
        msg.height      = 1
        msg.width       = int(points.shape[0])
        msg.fields      = fields
        msg.is_bigendian = False
        msg.point_step  = 12
        msg.row_step    = msg.point_step * msg.width
        msg.is_dense    = False
        msg.data        = points.tobytes()
        return msg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ZMQ stereo receiver → Foundation Stereo → ROS2 topics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ZMQ
    p.add_argument("--host",   default="localhost",
                   help="Drone host to pull frames from")
    p.add_argument("--port",   type=int, default=5555,
                   help="ZMQ PULL port (matches stream_synced_images.py PUSH port)")
    # Backend
    p.add_argument("--backend", default="pytorch", choices=["pytorch", "tensorrt"],
                   help="Inference backend")
    p.add_argument("--device",  default="cuda", choices=["cuda", "cpu"])
    # PyTorch args
    p.add_argument("--model-dir",   default="",
                   help="[pytorch] Path to model_best_bp2_serialize.pth "
                        "(cfg.yaml must be in same dir)")
    p.add_argument("--valid-iters", type=int, default=8,
                   help="[pytorch] GRU refinement iterations")
    p.add_argument("--max-disp",    type=int, default=192,
                   help="[pytorch] Maximum disparity search range (pixels)")
    p.add_argument("--hiera",       type=int, default=0,
                   help="[pytorch] Hierarchical inference (0=off, 1=on)")
    p.add_argument("--scale",       type=float, default=1.0,
                   help="[pytorch] Image downscale factor (1.0 = no scaling)")
    # TensorRT args
    p.add_argument("--trt-engine-dir",    default="",
                   help="[tensorrt] Directory containing feature_runner.engine and post_runner.engine")
    p.add_argument("--trt-cfg-file",      default="",
                   help="[tensorrt] Path to onnx.yaml (default: <trt-engine-dir>/onnx.yaml)")
    p.add_argument("--trt-input-height",  type=int, default=0,
                   help="[tensorrt] Static input height (0 = auto-detect from engine)")
    p.add_argument("--trt-input-width",   type=int, default=0,
                   help="[tensorrt] Static input width  (0 = auto-detect from engine)")
    # Shared
    p.add_argument("--zfar", type=float, default=5.0,
                   help="Max depth for pointcloud (metres; <=0 = no limit)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import torch
    torch.autograd.set_grad_enabled(False)

    args = parse_args()

    node_obj = ZmqFoundationStereoNode(
        zmq_host=args.host,
        zmq_port=args.port,
        backend=args.backend,
        model_dir=args.model_dir,
        trt_engine_dir=args.trt_engine_dir,
        trt_cfg_file=args.trt_cfg_file,
        trt_input_height=args.trt_input_height,
        trt_input_width=args.trt_input_width,
        device=args.device,
        valid_iters=args.valid_iters,
        max_disp=args.max_disp,
        hiera=args.hiera,
        scale=args.scale,
        remove_invisible=True,
        zfar=args.zfar,
    )

    # --- ZMQ PULL socket ---
    ctx  = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    sock.setsockopt(zmq.RCVHWM, 2)   # keep only 2 freshest frames
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(f"tcp://{args.host}:{args.port}")
    print(f"ZMQ PULL connected to tcp://{args.host}:{args.port}")

    # --- ROS2 publishers ---
    rclpy.init()
    node = rclpy.create_node("zmq_foundation_stereo_node")
    pub_left   = node.create_publisher(Image,       "/camera/left/image_rect", 10)
    pub_depth  = node.create_publisher(Image,       "/stereo/depth",            10)
    pub_points = node.create_publisher(PointCloud2, "/stereo/points",           10)
    pub_pose   = node.create_publisher(Odometry,    "/camera/pose/sample",      10)

    print("Publishing to /camera/left/image_rect, /stereo/depth, /stereo/points, /camera/pose/sample")
    print("Waiting for frames…  (Ctrl-C to stop)\n")

    received = 0
    try:
        while rclpy.ok():
            try:
                raw = sock.recv()
            except zmq.ZMQError as exc:
                print(f"ZMQ error: {exc}", flush=True)
                break

            try:
                frame = msgpack.unpackb(raw, raw=False)
                sec, nanosec = frame["ts"]
                pose_dict    = frame["pose"]
                left_rgb  = _jpeg_to_rgb(frame["left"])
                right_rgb = _jpeg_to_rgb(frame["right"])
            except Exception as exc:
                print(f"  WARNING: frame decode error: {exc}", flush=True)
                rclpy.spin_once(node, timeout_sec=0)
                continue

            # Foundation Stereo inference
            try:
                disp, sx, sy, crop_x, crop_y = node_obj.infer(left_rgb, right_rgb)
                depth = node_obj._disparity_to_depth(disp, sx, sy, crop_x, crop_y)
            except Exception as exc:
                print(f"  WARNING: inference error: {exc}", flush=True)
                rclpy.spin_once(node, timeout_sec=0)
                continue

            received += 1

            # Build ROS2 stamp
            stamp = rclpy.time.Time(seconds=sec, nanoseconds=nanosec).to_msg()

            # Build header (reused for all messages)
            header = Header()
            header.stamp    = stamp
            header.frame_id = "camera_left"

            # 1. Left image (BGR)
            left_bgr = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
            pub_left.publish(_np_to_image_msg(left_bgr, stamp, "camera_left", "bgr8"))

            # 2. Depth image (32FC1, metres)
            pub_depth.publish(_np_to_image_msg(depth, stamp, "camera_left", "32fc1"))

            # 3. PointCloud2
            pc_msg = node_obj._depth_to_pointcloud_msg(depth, header, sx, sy, crop_x, crop_y)
            pub_points.publish(pc_msg)

            # 4. Camera pose (Odometry)
            odom = Odometry()
            odom.header.stamp    = stamp
            odom.header.frame_id = "odom"
            odom.child_frame_id  = "camera_left"
            odom.pose.pose.position.x    = pose_dict["x"]
            odom.pose.pose.position.y    = pose_dict["y"]
            odom.pose.pose.position.z    = pose_dict["z"]
            odom.pose.pose.orientation.x = pose_dict["qx"]
            odom.pose.pose.orientation.y = pose_dict["qy"]
            odom.pose.pose.orientation.z = pose_dict["qz"]
            odom.pose.pose.orientation.w = pose_dict["qw"]
            pub_pose.publish(odom)

            print(
                f"[{received:>6}] ts={sec}_{nanosec:09d} | "
                f"depth shape={depth.shape} | "
                f"pose=({pose_dict['x']:+.2f},{pose_dict['y']:+.2f},{pose_dict['z']:+.2f})"
            )

            # Allow ROS2 to flush events without blocking
            rclpy.spin_once(node, timeout_sec=0)

    except KeyboardInterrupt:
        print(f"\nInterrupted — processed {received} frame(s).")
    finally:
        sock.close()
        ctx.term()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
