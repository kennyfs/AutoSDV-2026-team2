#!/usr/bin/env python3
"""Final-project autonomous mission sequencer for Autoware AD API.

Drives the full Corridor Navigation mission autonomously across the parking stop:
  1. Wait until localization is INITIALIZED (optionally initialize at LL 14 in sim).
  2. Clear any existing route and set Goal 1 inside the parking lanelet (default: LL 21).
  3. Engage autonomous mode (unless --no-engage-first is passed, in which case the
     operator clicks Auto in RViz after TA approval).
  4. Wait until RouteState == ARRIVED and the vehicle comes to rest inside the parking box.
  5. Hold stationary for --wait-sec seconds (default: 4.0 s).
  6. Automatically clear the route, set Goal 2 near the end of Segment 4 (default: LL 204),
     and re-engage autonomous mode without manual intervention.
  7. Monitor until RouteState == ARRIVED at Goal 2.

Goals are computed directly from final/map/lanelet2_map.osm so map edits take effect
automatically, and can be overridden with --goal1 / --goal2 (x,y,yaw_deg).

Examples:
    # Preview resolved start/goal poses without ROS:
    final/mission_sequencer.py --dry-run

    # Real car (after 2D Pose Estimate in RViz and TA approval to go):
    final/mission_sequencer.py

    # Real car (set Goal 1 first, let operator press Auto in RViz on TA command,
    # then automatically wait 4 s at parking and continue to Goal 2):
    final/mission_sequencer.py --no-engage-first

    # RC planning simulator (final/psim.sh):
    final/mission_sequencer.py --init-start --sim-time
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAP = REPO_ROOT / "final" / "map" / "lanelet2_map.osm"

DEFAULT_START_LANELET = 14
DEFAULT_GOAL1_LANELET = 21
DEFAULT_GOAL2_LANELET = 204

# Slightly past midpoint of LL 21 (length 3.25 m) so the longitudinal PID's ~0.3 m
# smooth-stop undershoot parks base_link near the center of the parking box.
DEFAULT_GOAL1_FRACTION = 0.55
# Stay 0.6 m short of the end of LL 204 so the car's front overhang (0.362 m) stays
# inside the lanelet when mission_planner checks check_footprint_inside_lanes.
DEFAULT_GOAL2_END_MARGIN = 0.6
DEFAULT_WAIT_SEC = 4.0
DEFAULT_STOP_SPEED_MPS = 0.05


@dataclass(frozen=True)
class Pose3D:
    x: float
    y: float
    z: float
    yaw: float  # radians, CCW from +x

    def quat(self) -> Tuple[float, float, float, float]:
        return (0.0, 0.0, math.sin(0.5 * self.yaw), math.cos(0.5 * self.yaw))

    def fmt(self) -> str:
        return (
            f"(x={self.x:.3f}, y={self.y:.3f}, z={self.z:.3f}, "
            f"yaw={math.degrees(self.yaw):.1f} deg)"
        )


@dataclass
class LaneletGeometry:
    lanelet_id: int
    centerline: List[Tuple[float, float, float]]  # [(x, y, z), ...]
    length: float


def _resample_polyline(
    pts: List[Tuple[float, float, float]], num_samples: int
) -> List[Tuple[float, float, float]]:
    if len(pts) == 1:
        return [pts[0]] * num_samples
    segs = [
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    ]
    total = sum(segs)
    if total <= 1e-9:
        return [pts[0]] * num_samples
    out: List[Tuple[float, float, float]] = []
    for k in range(num_samples):
        target = total * k / max(1, num_samples - 1)
        acc = 0.0
        for i, seg_len in enumerate(segs):
            if acc + seg_len >= target or i == len(segs) - 1:
                t = (target - acc) / seg_len if seg_len > 1e-9 else 0.0
                t = max(0.0, min(1.0, t))
                p0, p1 = pts[i], pts[i + 1]
                out.append(
                    (
                        p0[0] + t * (p1[0] - p0[0]),
                        p0[1] + t * (p1[1] - p0[1]),
                        p0[2] + t * (p1[2] - p0[2]),
                    )
                )
                break
            acc += seg_len
    return out


def load_lanelet_geometries(osm_path: Path) -> Dict[int, LaneletGeometry]:
    """Read local_x/local_y/ele road lanelet centerlines from a Lanelet2 OSM file."""
    tree = ET.parse(osm_path)
    root = tree.getroot()

    nodes: Dict[str, Tuple[float, float, float]] = {}
    for node in root.findall("node"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in node.findall("tag")}
        if "local_x" not in tags or "local_y" not in tags:
            continue
        nodes[node.attrib["id"]] = (
            float(tags["local_x"]),
            float(tags["local_y"]),
            float(tags.get("ele", "0.0")),
        )

    ways: Dict[str, List[str]] = {
        w.attrib["id"]: [nd.attrib["ref"] for nd in w.findall("nd")]
        for w in root.findall("way")
    }

    lanelets: Dict[int, LaneletGeometry] = {}
    for rel in root.findall("relation"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in rel.findall("tag")}
        if tags.get("type") != "lanelet":
            continue
        members = {m.attrib["role"]: m.attrib["ref"] for m in rel.findall("member")}
        if "left" not in members or "right" not in members:
            continue
        left_pts = [nodes[nid] for nid in ways[members["left"]]]
        right_pts = [nodes[nid] for nid in ways[members["right"]]]
        n = max(len(left_pts), len(right_pts), 2)
        left_s = _resample_polyline(left_pts, n)
        right_s = _resample_polyline(right_pts, n)
        center = [
            (
                0.5 * (left_s[i][0] + right_s[i][0]),
                0.5 * (left_s[i][1] + right_s[i][1]),
                0.5 * (left_s[i][2] + right_s[i][2]),
            )
            for i in range(n)
        ]
        length = sum(
            math.hypot(center[i + 1][0] - center[i][0], center[i + 1][1] - center[i][1])
            for i in range(len(center) - 1)
        )
        lid = int(rel.attrib["id"])
        lanelets[lid] = LaneletGeometry(lanelet_id=lid, centerline=center, length=length)
    return lanelets


def pose_along_lanelet(geom: LaneletGeometry, distance_m: float) -> Pose3D:
    """Return the pose at arc-length distance_m (clamped to [0, length]) along a lanelet."""
    pts = geom.centerline
    if len(pts) < 2:
        raise ValueError(f"lanelet {geom.lanelet_id} has fewer than 2 centerline points")
    target = max(0.0, min(geom.length, distance_m))
    acc = 0.0
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        seg_len = math.hypot(dx, dy)
        if acc + seg_len >= target or i == len(pts) - 2:
            t = (target - acc) / seg_len if seg_len > 1e-9 else 0.0
            t = max(0.0, min(1.0, t))
            return Pose3D(
                x=p0[0] + t * dx,
                y=p0[1] + t * dy,
                z=p0[2] + t * (p1[2] - p0[2]),
                yaw=math.atan2(dy, dx),
            )
        acc += seg_len
    p0, p1 = pts[-2], pts[-1]
    return Pose3D(p1[0], p1[1], p1[2], math.atan2(p1[1] - p0[1], p1[0] - p0[0]))


def parse_pose_override(spec: str) -> Pose3D:
    """Parse 'x,y,yaw_deg' or 'x,y,z,yaw_deg' into a Pose3D."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) == 3:
        x, y, yaw_deg = (float(v) for v in parts)
        return Pose3D(x=x, y=y, z=0.0, yaw=math.radians(yaw_deg))
    if len(parts) == 4:
        x, y, z, yaw_deg = (float(v) for v in parts)
        return Pose3D(x=x, y=y, z=z, yaw=math.radians(yaw_deg))
    raise argparse.ArgumentTypeError(
        f"expected 'x,y,yaw_deg' or 'x,y,z,yaw_deg', got {spec!r}"
    )


def resolve_mission_poses(
    osm_path: Path,
    *,
    start_lanelet: int = DEFAULT_START_LANELET,
    goal1_lanelet: int = DEFAULT_GOAL1_LANELET,
    goal1_fraction: float = DEFAULT_GOAL1_FRACTION,
    goal2_lanelet: int = DEFAULT_GOAL2_LANELET,
    goal2_end_margin: float = DEFAULT_GOAL2_END_MARGIN,
    goal1_override: Optional[Pose3D] = None,
    goal2_override: Optional[Pose3D] = None,
) -> Tuple[Optional[Pose3D], Pose3D, Pose3D]:
    """Compute (start_pose, goal1_pose, goal2_pose) from the OSM map + any overrides."""
    lanelets = load_lanelet_geometries(osm_path) if osm_path.is_file() else {}

    def get_ll(lid: int, label: str) -> LaneletGeometry:
        if lid not in lanelets:
            avail = sorted(lanelets.keys())
            raise ValueError(
                f"{label} lanelet {lid} not found in {osm_path} (available: {avail})"
            )
        return lanelets[lid]

    start_pose = None
    if start_lanelet in lanelets:
        ll_start = lanelets[start_lanelet]
        # Place simulated start near the map origin (2.7 m into LL 14) or 1.0 m into LL 14.
        start_pose = pose_along_lanelet(ll_start, min(2.7, 0.5 * ll_start.length))

    if goal1_override is not None:
        goal1 = goal1_override
    else:
        ll1 = get_ll(goal1_lanelet, "Goal 1 (parking)")
        goal1 = pose_along_lanelet(ll1, ll1.length * max(0.0, min(1.0, goal1_fraction)))

    if goal2_override is not None:
        goal2 = goal2_override
    else:
        ll2 = get_ll(goal2_lanelet, "Goal 2 (Segment 4 end)")
        dist = max(0.5 * ll2.length, ll2.length - goal2_end_margin)
        goal2 = pose_along_lanelet(ll2, dist)

    return start_pose, goal1, goal2


# ------------------------------------------------------------------ AD API & Sequencer


class RouteStateCode:
    UNKNOWN = 0
    UNSET = 1
    SET = 2
    ARRIVED = 3
    CHANGING = 4


class OperationModeCode:
    UNKNOWN = 0
    STOP = 1
    AUTONOMOUS = 2
    LOCAL = 3
    REMOTE = 4


class LocalizationStateCode:
    UNKNOWN = 0
    UNINITIALIZED = 1
    INITIALIZING = 2
    INITIALIZED = 3


class MissionSequencer:
    """Pure state-machine driver over an AD API client interface (ROS or mock)."""

    def __init__(
        self,
        api,
        goal1: Pose3D,
        goal2: Pose3D,
        *,
        wait_sec: float = DEFAULT_WAIT_SEC,
        engage_first: bool = True,
        init_pose: Optional[Pose3D] = None,
        stop_speed_mps: float = DEFAULT_STOP_SPEED_MPS,
        service_timeout_sec: float = 60.0,
        leg1_timeout_sec: float = 300.0,
        leg2_timeout_sec: float = 600.0,
        log: Callable[[str], None] = print,
    ):
        self.api = api
        self.goal1 = goal1
        self.goal2 = goal2
        self.wait_sec = wait_sec
        self.engage_first = engage_first
        self.init_pose = init_pose
        self.stop_speed_mps = stop_speed_mps
        self.service_timeout_sec = service_timeout_sec
        self.leg1_timeout_sec = leg1_timeout_sec
        self.leg2_timeout_sec = leg2_timeout_sec
        self.log = log

    def _wait_and_log_progress(
        self,
        label: str,
        goal: Pose3D,
        timeout_sec: float,
        require_stopped: bool = False,
    ) -> bool:
        deadline = self.api.now() + timeout_sec
        last_log = self.api.now()
        while self.api.now() < deadline:
            self.api.spin(0.1)
            arrived = self.api.route_state == RouteStateCode.ARRIVED
            speed = abs(self.api.speed_mps())
            if arrived and (not require_stopped or speed <= self.stop_speed_mps):
                return True
            if self.api.now() - last_log >= 5.0:
                last_log = self.api.now()
                pose = self.api.pose()
                if pose is not None:
                    dist = math.hypot(goal.x - pose[0], goal.y - pose[1])
                    self.log(
                        f"[{label}] pos=({pose[0]:.2f}, {pose[1]:.2f}), "
                        f"v={speed:.2f} m/s, dist_to_goal={dist:.2f} m, "
                        f"route_state={self.api.route_state}, op_mode={self.api.op_mode}"
                    )
                else:
                    self.log(
                        f"[{label}] waiting... route_state={self.api.route_state}, "
                        f"op_mode={self.api.op_mode}"
                    )
        return False

    def run(self) -> int:
        # 1. Localization check (optional init for simulator)
        if self.init_pose is not None:
            self.log(f"[init] Initializing localization at {self.init_pose.fmt()}...")
            ok, msg = self.api.initialize_localization(self.init_pose)
            if not ok:
                self.log(f"[init] ERROR: initialize_localization failed: {msg}")
                return 1

        self.log("[init] Waiting for Localization == INITIALIZED...")
        if not self.api.wait_for(
            lambda: self.api.loc_state == LocalizationStateCode.INITIALIZED
            and self.api.pose() is not None,
            timeout=self.service_timeout_sec,
        ):
            self.log("[init] ERROR: timed out waiting for localization initialization")
            return 1
        p0 = self.api.pose()
        self.log(
            f"[init] Localization initialized at ({p0[0]:.2f}, {p0[1]:.2f}, "
            f"{math.degrees(p0[2]):.1f} deg)"
        )

        # 2. Set Goal 1 (Parking inside LL 21)
        self.log(f"[leg1] Setting Goal 1 (parking): {self.goal1.fmt()}")
        ok, msg = self.api.set_route(self.goal1, timeout=self.service_timeout_sec)
        if not ok:
            self.log(f"[leg1] ERROR: set_route for Goal 1 failed: {msg}")
            return 1
        self.log("[leg1] Goal 1 route SET")

        # 3. Engage autonomous mode (or wait for manual Auto click)
        if self.engage_first:
            self.log("[leg1] Waiting for autonomous mode available and engaging...")
            ok, msg = self.api.engage_when_available(timeout=self.service_timeout_sec)
            if not ok:
                self.log(f"[leg1] ERROR: failed to engage autonomous mode: {msg}")
                return 1
            self.log(f"[leg1] Autonomous mode engaged ({msg})")
        else:
            self.log(
                "[leg1] --no-engage-first active: press Auto in RViz on TA approval. "
                "Waiting for arrival at Goal 1..."
            )

        # 4. Wait for Goal 1 arrival + full stop
        if not self._wait_and_log_progress(
            "leg1", self.goal1, self.leg1_timeout_sec, require_stopped=True
        ):
            self.log("[leg1] ERROR: timed out waiting for arrival at Goal 1")
            return 1
        p1 = self.api.pose()
        self.log(
            f"[parking] ARRIVED and stopped at ({p1[0]:.2f}, {p1[1]:.2f}); "
            f"waiting {self.wait_sec:.1f} s inside parking box..."
        )

        # 5. Dwell inside parking box for wait_sec
        wait_end = self.api.now() + self.wait_sec
        while self.api.now() < wait_end:
            self.api.spin(0.05)
        self.log(f"[parking] {self.wait_sec:.1f} s dwell complete")

        # 6. Clear route, set Goal 2 (end of Segment 4 / LL 204), and re-engage automatically
        self.log(f"[leg2] Clearing Goal 1 and setting Goal 2: {self.goal2.fmt()}")
        ok, msg = self.api.set_route(self.goal2, timeout=self.service_timeout_sec)
        if not ok:
            self.log(f"[leg2] ERROR: set_route for Goal 2 failed: {msg}")
            return 1
        self.log("[leg2] Goal 2 route SET; engaging autonomous mode...")

        ok, msg = self.api.engage_when_available(timeout=self.service_timeout_sec)
        if not ok:
            self.log(f"[leg2] ERROR: failed to re-engage autonomous mode: {msg}")
            return 1
        self.log(f"[leg2] Autonomous mode re-engaged ({msg})")

        # 7. Monitor until Goal 2 arrival
        if not self._wait_and_log_progress(
            "leg2", self.goal2, self.leg2_timeout_sec, require_stopped=True
        ):
            self.log("[leg2] ERROR: timed out waiting for arrival at Goal 2")
            return 1
        p2 = self.api.pose()
        self.log(
            f"[done] Mission complete! ARRIVED at Goal 2 ({p2[0]:.2f}, {p2[1]:.2f})."
        )
        return 0


class RosAdApi:
    """Thin ROS 2 wrapper around Autoware 1.5.0 AD API topics and services."""

    def __init__(
        self,
        node,
        *,
        use_sim_time: bool = False,
        allow_goal_modification: bool = False,
    ):
        from autoware_adapi_v1_msgs.msg import (
            LocalizationInitializationState,
            OperationModeState,
            RouteState,
        )
        from autoware_adapi_v1_msgs.srv import (
            ChangeOperationMode,
            ClearRoute,
            InitializeLocalization,
            SetRoutePoints,
        )
        from autoware_vehicle_msgs.msg import VelocityReport
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

        self.node = node
        self.use_sim_time = use_sim_time
        self.allow_goal_modification = allow_goal_modification

        self._srv = {
            "init": node.create_client(
                InitializeLocalization, "/api/localization/initialize"
            ),
            "clear": node.create_client(ClearRoute, "/api/routing/clear_route"),
            "set": node.create_client(SetRoutePoints, "/api/routing/set_route_points"),
            "auto": node.create_client(
                ChangeOperationMode, "/api/operation_mode/change_to_autonomous"
            ),
        }
        self._types = {
            "init": InitializeLocalization,
            "clear": ClearRoute,
            "set": SetRoutePoints,
            "auto": ChangeOperationMode,
        }

        self.route_state: Optional[int] = None
        self.op_state = None
        self.loc_state: Optional[int] = None
        self._odom = None
        self._velocity_mps: Optional[float] = None

        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        node.create_subscription(
            RouteState,
            "/api/routing/state",
            lambda m: setattr(self, "route_state", int(m.state)),
            latched,
        )
        node.create_subscription(
            OperationModeState,
            "/api/operation_mode/state",
            lambda m: setattr(self, "op_state", m),
            latched,
        )
        node.create_subscription(
            LocalizationInitializationState,
            "/api/localization/initialization_state",
            lambda m: setattr(self, "loc_state", int(m.state)),
            latched,
        )
        node.create_subscription(
            Odometry,
            "/localization/kinematic_state",
            lambda m: setattr(self, "_odom", m),
            10,
        )
        node.create_subscription(
            VelocityReport,
            "/vehicle/status/velocity_status",
            lambda m: setattr(self, "_velocity_mps", float(m.longitudinal_velocity)),
            10,
        )

        if self.use_sim_time:
            t_wait = time.monotonic() + 5.0
            while (
                self.node.get_clock().now().nanoseconds == 0
                and time.monotonic() < t_wait
            ):
                self.spin(0.05)
            if self.node.get_clock().now().nanoseconds == 0:
                self.node.get_logger().warn(
                    "--sim-time set but /clock did not publish within 5 s; "
                    "falling back to wall clock"
                )
                self.use_sim_time = False

    @property
    def op_mode(self) -> Optional[int]:
        return int(self.op_state.mode) if self.op_state is not None else None

    def now(self) -> float:
        if self.use_sim_time:
            return self.node.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def spin(self, timeout_sec: float = 0.05) -> None:
        import rclpy

        rclpy.spin_once(self.node, timeout_sec=timeout_sec)

    def wait_for(self, predicate: Callable[[], bool], timeout: float) -> bool:
        deadline = self.now() + timeout
        while self.now() < deadline:
            self.spin(0.05)
            if predicate():
                return True
        return False

    def pose(self) -> Optional[Tuple[float, float, float]]:
        if self._odom is None:
            return None
        p = self._odom.pose.pose.position
        q = self._odom.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        return (float(p.x), float(p.y), yaw)

    def speed_mps(self) -> float:
        if self._velocity_mps is not None:
            return self._velocity_mps
        if self._odom is not None:
            return float(self._odom.twist.twist.linear.x)
        return 0.0

    def _call(self, key: str, request=None, timeout: float = 15.0) -> Tuple[bool, str]:
        import rclpy

        cli = self._srv[key]
        if not cli.wait_for_service(timeout_sec=timeout):
            return False, f"{cli.srv_name} not available"
        req = request if request is not None else self._types[key].Request()
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        res = fut.result()
        if res is None:
            return False, f"{cli.srv_name} timed out"
        return bool(res.status.success), res.status.message or f"code {res.status.code}"

    @staticmethod
    def _to_pose_msg(p: Pose3D):
        from geometry_msgs.msg import Pose

        msg = Pose()
        msg.position.x = p.x
        msg.position.y = p.y
        msg.position.z = p.z
        qx, qy, qz, qw = p.quat()
        msg.orientation.x = qx
        msg.orientation.y = qy
        msg.orientation.z = qz
        msg.orientation.w = qw
        return msg

    def initialize_localization(self, p: Pose3D) -> Tuple[bool, str]:
        from geometry_msgs.msg import PoseWithCovarianceStamped

        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.pose = self._to_pose_msg(p)
        msg.pose.covariance[0] = 0.25
        msg.pose.covariance[7] = 0.25
        msg.pose.covariance[35] = 0.06853891909122467
        req = self._types["init"].Request()
        req.pose = [msg]
        return self._call("init", req, timeout=30.0)

    def set_route(self, goal: Pose3D, timeout: float = 60.0) -> Tuple[bool, str]:
        req = self._types["set"].Request()
        req.header.frame_id = "map"
        req.goal = self._to_pose_msg(goal)
        req.option.allow_goal_modification = self.allow_goal_modification

        deadline = self.now() + timeout
        self.wait_for(lambda: self.route_state is not None, min(5.0, timeout))
        ok, msg = False, "not tried"
        while self.now() < deadline:
            if self.route_state != RouteStateCode.UNSET:
                clear_ok, clear_msg = self._call("clear", timeout=10.0)
                if not clear_ok:
                    msg = f"clear_route: {clear_msg}"
                self.wait_for(lambda: self.route_state == RouteStateCode.UNSET, 5.0)
            req.header.stamp = self.node.get_clock().now().to_msg()
            ok, msg = self._call("set", req, timeout=20.0)
            if ok:
                if self.wait_for(
                    lambda: self.route_state == RouteStateCode.SET, 5.0
                ):
                    return True, msg
                if self.route_state != RouteStateCode.ARRIVED:
                    return True, msg
                msg = "route_state remained ARRIVED after set_route_points"
            if "ERROR_PLANNER_FAILED" in msg or "Failed to plan" in msg:
                return False, msg
            self.wait_for(lambda: False, min(1.0, max(0.0, deadline - self.now())))
        return False, msg

    def engage_when_available(self, timeout: float = 60.0) -> Tuple[bool, str]:
        """Wait for autonomous availability and call change_to_autonomous with retry.

        After set_route_points, Autoware briefly reports available from the old state or
        returns 'The target mode is not available' while planning catches up.
        """
        deadline = self.now() + timeout
        last_msg = "autonomous mode never became available"
        while self.now() < deadline:
            remaining = max(0.0, deadline - self.now())
            ready = self.wait_for(
                lambda: self.op_state is not None
                and bool(self.op_state.is_autonomous_mode_available),
                remaining,
            )
            if not ready:
                return False, last_msg
            ok, msg = self._call("auto", timeout=10.0)
            if ok:
                # Confirm transition into AUTONOMOUS (or already moving).
                self.wait_for(
                    lambda: self.op_mode == OperationModeCode.AUTONOMOUS,
                    min(5.0, max(0.0, deadline - self.now())),
                )
                return True, msg
            if self.op_mode == OperationModeCode.AUTONOMOUS:
                return True, "already autonomous"
            last_msg = f"change_to_autonomous refused: {msg}"
            self.wait_for(lambda: False, min(0.5, max(0.0, deadline - self.now())))
        return False, last_msg


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Autonomous two-leg mission sequencer: route to parking (LL 21), "
            "wait once ARRIVED, then route to Segment 4 end (LL 204) and re-engage."
        )
    )
    ap.add_argument(
        "--map",
        type=Path,
        default=DEFAULT_MAP,
        help=f"Lanelet2 OSM map path (default: {DEFAULT_MAP})",
    )
    ap.add_argument(
        "--goal1-lanelet",
        type=int,
        default=DEFAULT_GOAL1_LANELET,
        help=f"Parking lanelet ID for Goal 1 (default: {DEFAULT_GOAL1_LANELET})",
    )
    ap.add_argument(
        "--goal1-fraction",
        type=float,
        default=DEFAULT_GOAL1_FRACTION,
        help=f"Fraction [0..1] along Goal 1 lanelet (default: {DEFAULT_GOAL1_FRACTION})",
    )
    ap.add_argument(
        "--goal2-lanelet",
        type=int,
        default=DEFAULT_GOAL2_LANELET,
        help=f"Final lanelet ID for Goal 2 (default: {DEFAULT_GOAL2_LANELET})",
    )
    ap.add_argument(
        "--goal2-end-margin",
        type=float,
        default=DEFAULT_GOAL2_END_MARGIN,
        help=(
            "Meters before end of Goal 2 lanelet to place Goal 2 so the vehicle "
            f"footprint stays inside the lane (default: {DEFAULT_GOAL2_END_MARGIN})"
        ),
    )
    ap.add_argument(
        "--goal1",
        type=parse_pose_override,
        default=None,
        help="Explicit Goal 1 override as 'x,y,yaw_deg' or 'x,y,z,yaw_deg'",
    )
    ap.add_argument(
        "--goal2",
        type=parse_pose_override,
        default=None,
        help="Explicit Goal 2 override as 'x,y,yaw_deg' or 'x,y,z,yaw_deg'",
    )
    ap.add_argument(
        "--wait-sec",
        type=float,
        default=DEFAULT_WAIT_SEC,
        help=f"Seconds to remain stopped inside parking after ARRIVED (default: {DEFAULT_WAIT_SEC})",
    )
    ap.add_argument(
        "--no-engage-first",
        action="store_true",
        help=(
            "Set Goal 1 and wait for the operator to press Auto in RViz (for TA "
            "approval), then automatically wait at parking and engage Goal 2."
        ),
    )
    ap.add_argument(
        "--init-start",
        action="store_true",
        help="Initialize localization on start lanelet (LL 14) — useful in final/psim.sh.",
    )
    ap.add_argument(
        "--sim-time",
        action="store_true",
        help="Use /clock (ROS sim time) for timestamps and the parking dwell timer.",
    )
    ap.add_argument(
        "--allow-goal-modification",
        action="store_true",
        help="Set SetRoutePoints.option.allow_goal_modification=True (default: False).",
    )
    ap.add_argument(
        "--service-timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for localization, routing, and autonomous mode (default: 60).",
    )
    ap.add_argument(
        "--leg1-timeout",
        type=float,
        default=300.0,
        help="Seconds allowed to reach Goal 1 (default: 300).",
    )
    ap.add_argument(
        "--leg2-timeout",
        type=float,
        default=600.0,
        help="Seconds allowed to reach Goal 2 after parking wait (default: 600).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved Goal 1 / Goal 2 poses from the map and exit without ROS.",
    )
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    cli_argv = (
        raw_argv[: raw_argv.index("--ros-args")]
        if "--ros-args" in raw_argv
        else raw_argv
    )
    args = build_arg_parser().parse_args(cli_argv)
    try:
        start_pose, goal1, goal2 = resolve_mission_poses(
            args.map,
            goal1_lanelet=args.goal1_lanelet,
            goal1_fraction=args.goal1_fraction,
            goal2_lanelet=args.goal2_lanelet,
            goal2_end_margin=args.goal2_end_margin,
            goal1_override=args.goal1,
            goal2_override=args.goal2,
        )
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(f"Map:    {args.map}")
    if start_pose is not None:
        print(f"Start:  {start_pose.fmt()} (LL {DEFAULT_START_LANELET})")
    print(f"Goal 1: {goal1.fmt()} (parking, LL {args.goal1_lanelet})")
    print(f"Wait:   {args.wait_sec:.1f} s after RouteState == ARRIVED and stopped")
    print(f"Goal 2: {goal2.fmt()} (Segment 4 end, LL {args.goal2_lanelet})")
    if args.dry_run:
        return 0

    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    rclpy.init(args=raw_argv)
    param_overrides = (
        [Parameter("use_sim_time", value=True)] if args.sim_time else []
    )
    node = Node("final_mission_sequencer", parameter_overrides=param_overrides)
    api = RosAdApi(
        node,
        use_sim_time=args.sim_time,
        allow_goal_modification=args.allow_goal_modification,
    )
    sequencer = MissionSequencer(
        api,
        goal1=goal1,
        goal2=goal2,
        wait_sec=args.wait_sec,
        engage_first=not args.no_engage_first,
        init_pose=start_pose if args.init_start else None,
        service_timeout_sec=args.service_timeout,
        leg1_timeout_sec=args.leg1_timeout,
        leg2_timeout_sec=args.leg2_timeout,
        log=lambda msg: node.get_logger().info(msg),
    )
    try:
        return sequencer.run()
    except KeyboardInterrupt:
        node.get_logger().info("Interrupted by user")
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
