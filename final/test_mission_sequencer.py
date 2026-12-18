"""Unit tests for final/mission_sequencer.py (no ROS runtime required)."""

import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mission_sequencer as ms  # noqa: E402


class FakeAdApi:
    """Deterministic fake AD API stepping simulated time on spin()."""

    def __init__(self, *, leg1_arrive_at=3.0, leg1_stop_at=3.5, leg2_arrive_at=12.0):
        self.t = 0.0
        self.loc_state = ms.LocalizationStateCode.INITIALIZED
        self.route_state = ms.RouteStateCode.UNSET
        self.op_mode = ms.OperationModeCode.STOP
        self._pose = (0.0, 0.64, math.pi)
        self._speed = 0.0
        self.leg1_arrive_at = leg1_arrive_at
        self.leg1_stop_at = leg1_stop_at
        self.leg2_arrive_at = leg2_arrive_at
        self.leg = 0
        self.events = []
        self.fail_engage_on_leg = None

    def now(self):
        return self.t

    def pose(self):
        return self._pose

    def speed_mps(self):
        return self._speed

    def initialize_localization(self, p):
        self.events.append(("init", self.t, p))
        self.loc_state = ms.LocalizationStateCode.INITIALIZED
        self._pose = (p.x, p.y, p.yaw)
        return True, "ok"

    def set_route(self, goal, timeout=60.0):
        self.leg += 1
        self.events.append((f"set_route_{self.leg}", round(self.t, 3), goal))
        self.route_state = ms.RouteStateCode.SET
        self.op_mode = ms.OperationModeCode.STOP
        return True, "ok"

    def engage_when_available(self, timeout=60.0):
        self.events.append((f"engage_{self.leg}", round(self.t, 3)))
        if self.fail_engage_on_leg == self.leg:
            return False, "mock engage failure"
        self.op_mode = ms.OperationModeCode.AUTONOMOUS
        self._speed = 1.0
        return True, "ok"

    def spin(self, timeout_sec=0.05):
        self.t += timeout_sec
        if self.leg == 1:
            if self.t >= self.leg1_arrive_at:
                self.route_state = ms.RouteStateCode.ARRIVED
                self._pose = (-9.31, 2.24, math.pi)
            if self.t >= self.leg1_stop_at:
                self._speed = 0.0
        elif self.leg == 2:
            if self.t >= self.leg2_arrive_at:
                self.route_state = ms.RouteStateCode.ARRIVED
                self._pose = (2.96, 25.72, 0.0)
                self._speed = 0.0

    def wait_for(self, predicate, timeout):
        deadline = self.t + timeout
        while self.t < deadline:
            if predicate():
                return True
            self.spin(0.05)
        return predicate()


def test_resolve_poses_from_final_map():
    start, g1, g2 = ms.resolve_mission_poses(ms.DEFAULT_MAP)
    assert start is not None
    # Start on LL 14 heading west (~177 deg)
    assert -1.0 < start.x < 2.7
    assert 0.4 < start.y < 1.0
    assert abs(math.degrees(start.yaw) - 176.7) < 1.0

    # Goal 1 inside LL 21 (x in [-10.77, -7.52], y == 2.2414, yaw == 180 deg)
    assert -10.77 < g1.x < -7.52
    assert math.isclose(g1.y, 2.2414, abs_tol=1e-3)
    assert abs(abs(math.degrees(g1.yaw)) - 180.0) < 0.1
    qx, qy, qz, qw = g1.quat()
    assert math.isclose(qx * qx + qy * qy + qz * qz + qw * qw, 1.0, abs_tol=1e-9)

    # Goal 2 near end of LL 204 (0.6 m before x=3.558 -> x~2.958, y~25.724, yaw~0 deg)
    assert math.isclose(g2.x, 2.958, abs_tol=0.02)
    assert math.isclose(g2.y, 25.724, abs_tol=0.02)
    assert abs(math.degrees(g2.yaw)) < 1.0


def test_parse_pose_override():
    p3 = ms.parse_pose_override("-9.0, 2.24, 180")
    assert p3.x == -9.0 and p3.y == 2.24 and p3.z == 0.0
    assert math.isclose(p3.yaw, math.pi, abs_tol=1e-9)

    p4 = ms.parse_pose_override("3.0, 25.7, -0.1, 0")
    assert p4.x == 3.0 and p4.y == 25.7 and p4.z == -0.1 and p4.yaw == 0.0


def test_sequencer_full_two_leg_mission_waits_after_stop():
    _, g1, g2 = ms.resolve_mission_poses(ms.DEFAULT_MAP)
    api = FakeAdApi(leg1_arrive_at=3.0, leg1_stop_at=3.5, leg2_arrive_at=12.0)
    logs = []
    seq = ms.MissionSequencer(
        api, g1, g2, wait_sec=4.0, engage_first=True, log=logs.append
    )
    assert seq.run() == 0

    names = [e[0] for e in api.events]
    assert names == ["set_route_1", "engage_1", "set_route_2", "engage_2"]
    # Goal 2 must be set >= 4.0 s after leg1_stop_at (3.5 s -> >= 7.5 s), not leg1_arrive_at (3.0 s)
    t_set2 = api.events[2][1]
    assert t_set2 >= 7.5, f"expected >= 7.5 s dwell after full stop, got {t_set2}"
    assert api.events[0][2] == g1
    assert api.events[2][2] == g2


def test_sequencer_no_engage_first_still_reengages_leg2():
    _, g1, g2 = ms.resolve_mission_poses(ms.DEFAULT_MAP)
    api = FakeAdApi(leg1_arrive_at=2.0, leg1_stop_at=2.0, leg2_arrive_at=10.0)
    seq = ms.MissionSequencer(
        api, g1, g2, wait_sec=3.0, engage_first=False, log=lambda _: None
    )
    assert seq.run() == 0
    names = [e[0] for e in api.events]
    assert names == ["set_route_1", "set_route_2", "engage_2"]
    assert api.events[1][1] >= 5.0


def test_sequencer_fails_cleanly_if_leg2_engage_fails():
    _, g1, g2 = ms.resolve_mission_poses(ms.DEFAULT_MAP)
    api = FakeAdApi(leg1_arrive_at=1.0, leg1_stop_at=1.0, leg2_arrive_at=10.0)
    api.fail_engage_on_leg = 2
    seq = ms.MissionSequencer(
        api, g1, g2, wait_sec=3.0, engage_first=True, log=lambda _: None
    )
    assert seq.run() == 1
