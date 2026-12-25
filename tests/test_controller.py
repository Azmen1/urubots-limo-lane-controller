#!/usr/bin/env python3
"""Deterministic synthetic-frame unit tests for RightLaneController and repo configs."""

from __future__ import annotations

import glob
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from right_lane_controller import RightLaneConfig, RightLaneController

ROOT = Path(__file__).resolve().parent.parent


def make_road_frame(
    cfg: RightLaneConfig,
    lane_shift_px: float = 0.0,
    cone_box: tuple[int, int, int, int] | None = None,
    dashed_period: int = 12,
    dashed_on: int = 5,
    in_left_lane: bool = False,
) -> np.ndarray:
    """Render a synthetic 160x120 BGR two-lane road image.

    When ``in_left_lane=False``, the right lane is centered around
    ``car_x + lane_shift_px`` (dashed divider on the left, solid border on the
    right, optional solid far-left border).

    When ``in_left_lane=True``, the left lane is centered around
    ``car_x + lane_shift_px`` (solid border on the left, dashed divider on the
    right, optional solid far-right border).
    """
    h, w = cfg.proc_h, cfg.proc_w
    frame = np.full((h, w, 3), 55, dtype=np.uint8)
    # Sky / background above horizon
    frame[: cfg.horizon_y, :] = (90, 90, 90)

    white = (245, 245, 245)
    for y in range(cfg.horizon_y, h):
        lane_w = max(10.0, cfg.width_slope * (y - cfg.width_y0))
        thick = 2 if y < 72 else 3
        cx_tracked = cfg.car_x + lane_shift_px
        x_left = int(round(cx_tracked - 0.5 * lane_w))
        x_right = int(round(cx_tracked + 0.5 * lane_w))
        draw_dash = ((y - cfg.horizon_y) % dashed_period) < dashed_on

        if not in_left_lane:
            # Right lane: dashed center divider (left), solid outer right border
            x_far_left = int(round(x_left - lane_w))
            if 0 <= x_right < w:
                cv2.line(frame, (x_right, y), (x_right, y), white, thick)
            if draw_dash and 0 <= x_left < w:
                cv2.line(frame, (x_left, y), (x_left, y), white, max(1, thick - 1))
            if 0 <= x_far_left < w:
                cv2.line(frame, (x_far_left, y), (x_far_left, y), white, thick)
        else:
            # Left lane: solid outer left border, dashed center divider (right)
            x_far_right = int(round(x_right + lane_w))
            if 0 <= x_left < w:
                cv2.line(frame, (x_left, y), (x_left, y), white, thick)
            if draw_dash and 0 <= x_right < w:
                cv2.line(frame, (x_right, y), (x_right, y), white, max(1, thick - 1))
            if 0 <= x_far_right < w:
                cv2.line(frame, (x_far_right, y), (x_far_right, y), white, thick)

    if cone_box is not None:
        x0, y0, cw, ch = cone_box
        pts = np.array(
            [
                [x0 + cw // 2, y0],
                [x0, y0 + ch],
                [x0 + cw, y0 + ch],
            ],
            dtype=np.int32,
        )
        # Vivid orange in BGR (HSV ~ H=14, S=255, V=255)
        cv2.fillConvexPoly(frame, pts, (0, 120, 255))

    return frame


class TestRightLaneController(unittest.TestCase):
    def test_centered_right_lane(self) -> None:
        cfg = RightLaneConfig(avoid_cones=False)
        ctrl = RightLaneController(cfg)
        frame = make_road_frame(cfg, lane_shift_px=0.0)

        for i in range(5):
            steer, throttle, brake, debug = ctrl.step(frame, now=i * 0.05)

        self.assertTrue(debug["valid"])
        self.assertLess(abs(steer), 0.25)
        self.assertGreater(throttle, 0.0)
        self.assertEqual(brake, 0.0)
        self.assertEqual(ctrl.cone_state, "RIGHT")
        self.assertFalse(debug["wrong_lane"])

    def test_lateral_centering_direction(self) -> None:
        cfg = RightLaneConfig(avoid_cones=False)

        ctrl_right = RightLaneController(cfg)
        frame_right = make_road_frame(cfg, lane_shift_px=14.0)
        for i in range(4):
            steer_right, _, _, dbg_r = ctrl_right.step(frame_right, now=i * 0.05)

        ctrl_left = RightLaneController(cfg)
        frame_left = make_road_frame(cfg, lane_shift_px=-14.0)
        for i in range(4):
            steer_left, _, _, dbg_l = ctrl_left.step(frame_left, now=i * 0.05)

        self.assertTrue(dbg_r["valid"])
        self.assertTrue(dbg_l["valid"])
        self.assertGreater(steer_right, 0.0)
        self.assertLess(steer_left, 0.0)

    def test_cone_overtake_fsm_full_cycle(self) -> None:
        cfg = RightLaneConfig(avoid_cones=True, cone_pass_clear_frames=4)
        ctrl = RightLaneController(cfg)
        t = 0.0

        # 1. Start cleanly in RIGHT lane with no cone
        clear_right = make_road_frame(cfg, lane_shift_px=0.0, in_left_lane=False)
        for _ in range(3):
            ctrl.step(clear_right, now=t)
            t += 0.05
        self.assertEqual(ctrl.cone_state, "RIGHT")

        # 2. Orange cone appears ahead inside the RIGHT lane -> SHIFT_LEFT
        cone_ahead = make_road_frame(
            cfg,
            lane_shift_px=0.0,
            cone_box=(76, 54, 16, 20),
            in_left_lane=False,
        )
        ctrl.step(cone_ahead, now=t)
        t += 0.05
        self.assertEqual(ctrl.cone_state, "SHIFT_LEFT")

        # 3. Vehicle shifts into LEFT lane with cone passing on right flank -> PASS_CONE
        passing_left = make_road_frame(
            cfg,
            lane_shift_px=0.0,
            cone_box=(110, 62, 18, 22),
            in_left_lane=True,
        )
        for _ in range(6):
            ctrl.step(passing_left, now=t)
            t += 0.05
        self.assertEqual(ctrl.cone_state, "PASS_CONE")

        # 4. Cone clears camera view for cone_pass_clear_frames -> RETURN_RIGHT
        clear_left = make_road_frame(cfg, lane_shift_px=0.0, in_left_lane=True)
        for _ in range(cfg.cone_pass_clear_frames + 1):
            ctrl.step(clear_left, now=t)
            t += 0.05
        self.assertEqual(ctrl.cone_state, "RETURN_RIGHT")

        # 5. Vehicle re-enters RIGHT lane cleanly -> RIGHT
        for _ in range(10):
            ctrl.step(clear_right, now=t)
            t += 0.05
        self.assertEqual(ctrl.cone_state, "RIGHT")

    def test_ignores_left_lane_cone_when_in_right_lane(self) -> None:
        cfg = RightLaneConfig(avoid_cones=True)
        ctrl = RightLaneController(cfg)

        # Place cone strictly inside the adjacent LEFT lane (left of dashed divider)
        # At base_y=76, lane_w ~= 1.755 * (76 - 43.7) ~= 56.7 px, xl ~= 51.6 px.
        # So x in [12, 32] sits squarely in the LEFT lane.
        frame = make_road_frame(
            cfg,
            lane_shift_px=0.0,
            cone_box=(16, 56, 16, 20),
            in_left_lane=False,
        )
        for i in range(6):
            _, _, _, debug = ctrl.step(frame, now=i * 0.05)

        self.assertTrue(debug["valid"])
        self.assertEqual(ctrl.cone_state, "RIGHT")
        self.assertIsNone(debug["blocking_cone"])
        self.assertIsNotNone(debug["left_lane_cone"])

    def test_configs_and_benchmarks_valid_json(self) -> None:
        cfg_path = ROOT / "limo_lane_config.json"
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertIsInstance(cfg_data, dict)
        self.assertTrue(cfg_data)

        benchmark_files = sorted(glob.glob(str(ROOT / "benchmarks" / "*.json")))
        self.assertGreaterEqual(len(benchmark_files), 1)
        for bp in benchmark_files:
            data = json.loads(Path(bp).read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, bp)
            self.assertTrue(data, bp)


if __name__ == "__main__":
    unittest.main()
