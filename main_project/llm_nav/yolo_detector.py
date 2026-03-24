#!/usr/bin/env python3


# THIS FILE DOESNT GET USED RIGHT NOW ITS JUST A SKELETON


"""
yolo_detector.py
================
ROS2 node that runs YOLO World zero-shot object detection on a live camera
feed and maintains a semantic object map: label → 3-D world position.

The semantic map is published as a JSON string so any other node can
subscribe and know where objects are without a custom message type.

Subscriptions
-------------
  <image_topic>            (sensor_msgs/Image)       RGB camera frames
  <depth_topic>            (sensor_msgs/Image)       Depth frames [metres] (optional)
  <camera_info_topic>      (sensor_msgs/CameraInfo)  Camera intrinsics
  mavros/local_position/pose (geometry_msgs/PoseStamped)  Drone world pose
  /yolo_detector/set_classes (std_msgs/String)        JSON list of class names
                                                       to replace current classes

Publications
------------
  /semantic_map             (std_msgs/String)   JSON: {"label": [x, y, z], ...}
  /yolo_detector/status     (std_msgs/String)   Human-readable status

Parameters
----------
  image_topic        str   Default: /camera/color/image_raw
  depth_topic        str   Default: /camera/aligned_depth_to_color/image_raw
  camera_info_topic  str   Default: /camera/color/camera_info
  detection_rate     float Inference rate [Hz].  Default: 2.0
  detection_classes  str   JSON list of initial classes.
                           Default: '["person","bottle","cup","apple","chair"]'
  confidence         float YOLO confidence threshold. Default: 0.003
  nms_threshold      float NMS overlap threshold.    Default: 0.1
  camera_z_offset    float Vertical offset drone→camera [m]. Default: 0.0

Usage
-----
  ros2 run jinglers yolo_detector.py
  ros2 run jinglers yolo_detector.py --ros-args \
      -p detection_classes:='["apple","mug","person"]' \
      -p detection_rate:=1.0

Requirements
------------
  pip install inference-gpu[yolo-world]==0.9.12rc1 supervision==0.19.0rc3
  Also: cv_bridge (installed with ROS2 desktop)
"""

import json
import math
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

try:
    from cv_bridge import CvBridge
    _HAS_CV_BRIDGE = True
except ImportError:
    _HAS_CV_BRIDGE = False

try:
    import supervision as sv
    from inference.models.yolo_world.yolo_world import YOLOWorld
    _HAS_YOLO = True
except ImportError:
    _HAS_YOLO = False


# ===========================================================================
# 3-D projection helper
# ===========================================================================

def pixel_to_world(
    u: float,
    v: float,
    depth_m: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    drone_pose: PoseStamped,
    camera_z_offset: float = 0.0,
) -> Tuple[float, float, float]:
    """
    Back-project a pixel + depth to a world-frame 3-D point.

    Assumes the camera is mounted on the drone with no rotation relative to
    the drone body (forward = X, left = Y, up = Z).  A fixed vertical offset
    `camera_z_offset` can be set to account for camera placement.

    Returns (x, y, z) in world frame.
    """
    # Camera-frame coordinates
    x_cam = (u - cx) * depth_m / fx
    y_cam = (v - cy) * depth_m / fy
    z_cam = depth_m

    # Drone world position
    px = drone_pose.pose.position.x
    py = drone_pose.pose.position.y
    pz = drone_pose.pose.position.z + camera_z_offset

    # Drone orientation (quaternion → rotation matrix, simplified for yaw-only)
    q = drone_pose.pose.orientation
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    yaw = math.atan2(siny, cosy)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    # Rotate camera-frame point by drone yaw, then translate to world frame
    # Camera X (forward) → world (cos_y, sin_y)
    # Camera Y (left)    → world (-sin_y, cos_y)
    # Camera Z (up)      → world Z
    wx = px + cos_y * z_cam - sin_y * x_cam
    wy = py + sin_y * z_cam + cos_y * x_cam
    wz = pz - y_cam   # camera Y points down; world Z points up

    return (wx, wy, wz)


# ===========================================================================
# ROS2 Node
# ===========================================================================

class YoloDetectorNode(Node):

    def __init__(self):
        super().__init__('yolo_detector')

        # ---- Parameters ----
        self.declare_parameter('image_topic',       '/camera/color/image_raw')
        self.declare_parameter('depth_topic',       '/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/color/camera_info')
        self.declare_parameter('detection_rate',    2.0)
        self.declare_parameter('detection_classes', '["person","bottle","cup","apple","chair"]')
        self.declare_parameter('confidence',        0.003)
        self.declare_parameter('nms_threshold',     0.1)
        self.declare_parameter('camera_z_offset',   0.0)

        image_topic      = self.get_parameter('image_topic').value
        depth_topic      = self.get_parameter('depth_topic').value
        camera_info_topic = self.get_parameter('camera_info_topic').value
        self._rate       = self.get_parameter('detection_rate').value
        self._confidence = self.get_parameter('confidence').value
        self._nms_thresh = self.get_parameter('nms_threshold').value
        self._cam_z_off  = self.get_parameter('camera_z_offset').value

        classes_json = self.get_parameter('detection_classes').value
        self._classes: List[str] = json.loads(classes_json)

        # ---- YOLO World model ----
        if not _HAS_YOLO:
            self.get_logger().error(
                'inference / supervision not installed. '
                'Run: pip install "inference-gpu[yolo-world]==0.9.12rc1" supervision==0.19.0rc3'
            )
            self._model = None
        else:
            self.get_logger().info('Loading YOLO World model (yolo_world/l)…')
            self._model = YOLOWorld(model_id='yolo_world/l')
            self._model.set_classes(self._classes)
            self.get_logger().info(f'YOLO World ready. Classes: {self._classes}')

        # ---- cv_bridge ----
        self._bridge = CvBridge() if _HAS_CV_BRIDGE else None

        # ---- Shared state ----
        self._lock            = threading.Lock()
        self._latest_rgb:     Optional[np.ndarray] = None
        self._latest_depth:   Optional[np.ndarray] = None
        self._camera_info:    Optional[CameraInfo] = None
        self._drone_pose:     Optional[PoseStamped] = None
        self._semantic_map:   Dict[str, List[float]] = {}
        self._last_infer_t:   float = 0.0

        # ---- QoS ----
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ---- Subscribers ----
        self.create_subscription(Image,       image_topic,       self._rgb_cb,         sensor_qos)
        self.create_subscription(Image,       depth_topic,       self._depth_cb,       sensor_qos)
        self.create_subscription(CameraInfo,  camera_info_topic, self._camera_info_cb, reliable_qos)
        self.create_subscription(PoseStamped, 'mavros/local_position/pose', self._pose_cb, sensor_qos)
        self.create_subscription(String,      '/yolo_detector/set_classes', self._set_classes_cb, reliable_qos)

        # ---- Publishers ----
        self._pub_map    = self.create_publisher(String, '/semantic_map',          10)
        self._pub_status = self.create_publisher(String, '/yolo_detector/status',  10)

        # ---- Inference timer ----
        self.create_timer(1.0 / self._rate, self._inference_loop)

        self.get_logger().info(
            f'YoloDetectorNode ready | rate={self._rate} Hz | '
            f'classes={self._classes} | '
            f'cv_bridge={"yes" if _HAS_CV_BRIDGE else "no"}'
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _rgb_cb(self, msg: Image) -> None:
        if self._bridge is None:
            return
        try:
            img = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            with self._lock:
                self._latest_rgb = img
        except Exception as e:
            self.get_logger().warn(f'RGB convert error: {e}')

    def _depth_cb(self, msg: Image) -> None:
        if self._bridge is None:
            return
        try:
            # Depth images are typically 16UC1 (mm) or 32FC1 (m)
            enc = msg.encoding
            if enc == '32FC1':
                depth = self._bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
            else:
                raw = self._bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
                depth = raw.astype(np.float32) / 1000.0  # mm → m
            with self._lock:
                self._latest_depth = depth
        except Exception as e:
            self.get_logger().warn(f'Depth convert error: {e}')

    def _camera_info_cb(self, msg: CameraInfo) -> None:
        with self._lock:
            self._camera_info = msg

    def _pose_cb(self, msg: PoseStamped) -> None:
        with self._lock:
            self._drone_pose = msg

    def _set_classes_cb(self, msg: String) -> None:
        try:
            new_classes = json.loads(msg.data)
            if not isinstance(new_classes, list):
                raise ValueError('Expected a JSON list')
            with self._lock:
                self._classes = new_classes
                if self._model is not None:
                    self._model.set_classes(self._classes)
            self.get_logger().info(f'Detection classes updated: {self._classes}')
            self._set_status(f'Classes: {self._classes}')
        except Exception as e:
            self.get_logger().warn(f'set_classes error: {e}')

    # ------------------------------------------------------------------
    # Inference loop
    # ------------------------------------------------------------------

    def _inference_loop(self) -> None:
        if self._model is None:
            return

        with self._lock:
            rgb   = self._latest_rgb
            depth = self._latest_depth
            info  = self._camera_info
            pose  = self._drone_pose

        if rgb is None:
            self._set_status('Waiting for camera image…')
            return

        # Run YOLO World inference
        try:
            result = self._model.infer(rgb, confidence=self._confidence)
        except Exception as e:
            self.get_logger().warn(f'YOLO inference error: {e}')
            return

        detections = sv.Detections.from_inference(result)

        # NMS
        detections = detections.with_nms(threshold=self._nms_thresh)

        # Filter detections that fill >10% of the frame (likely background)
        h, w = rgb.shape[:2]
        frame_area = h * w
        if len(detections) > 0:
            keep = (detections.area / frame_area) < 0.10
            detections = detections[keep]

        if len(detections) == 0:
            self._set_status(f'No detections. Classes: {self._classes}')
            self._publish_map()
            return

        # Build / update semantic map
        with self._lock:
            classes = list(self._classes)

        updated = []
        for i in range(len(detections)):
            class_id   = int(detections.class_id[i])
            confidence = float(detections.confidence[i])
            label      = classes[class_id] if class_id < len(classes) else f'class_{class_id}'

            # Bounding box centre in pixel space
            x1, y1, x2, y2 = detections.xyxy[i]
            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0

            # 3-D position
            xyz = self._project_to_world(u, v, depth, info, pose)

            with self._lock:
                if xyz is not None:
                    self._semantic_map[label] = list(xyz)
                elif label not in self._semantic_map:
                    self._semantic_map[label] = None  # seen but no depth yet

            updated.append(f'{label}({confidence:.2f})')

        self._set_status(f'Detected: {", ".join(updated)}')
        self._publish_map()

    # ------------------------------------------------------------------
    # 3-D projection
    # ------------------------------------------------------------------

    def _project_to_world(
        self,
        u: float,
        v: float,
        depth_img: Optional[np.ndarray],
        camera_info: Optional[CameraInfo],
        drone_pose: Optional[PoseStamped],
    ) -> Optional[Tuple[float, float, float]]:
        """Return world-frame (x, y, z) or None if data is unavailable."""
        if depth_img is None or camera_info is None or drone_pose is None:
            return None

        ui, vi = int(round(u)), int(round(v))
        h, w = depth_img.shape[:2]
        if not (0 <= vi < h and 0 <= ui < w):
            return None

        depth_m = float(depth_img[vi, ui])
        if depth_m <= 0.0 or not math.isfinite(depth_m):
            return None

        k = camera_info.k   # 3×3 intrinsic matrix (row-major)
        fx, fy, cx, cy = k[0], k[4], k[2], k[5]

        return pixel_to_world(u, v, depth_m, fx, fy, cx, cy, drone_pose, self._cam_z_off)

    # ------------------------------------------------------------------
    # Publishers
    # ------------------------------------------------------------------

    def _publish_map(self) -> None:
        with self._lock:
            snapshot = dict(self._semantic_map)
        msg = String()
        msg.data = json.dumps(snapshot)
        self._pub_map.publish(msg)

    def _set_status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self._pub_status.publish(msg)


# ===========================================================================
# Entry point
# ===========================================================================

def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
