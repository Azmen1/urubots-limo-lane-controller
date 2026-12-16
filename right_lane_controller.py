#!/usr/bin/env python3
"""Vision-only right-lane centering + left-overtake cone avoidance controller
for Urubots Car / DonkeySim.

Behavior:
  - Normal driving: strictly centered inside the RIGHT lane
      * Right boundary: SOLID white outer edge line
      * Left boundary:  DASHED white center divider line
  - With avoid_cones=True: when an orange cone blocks the RIGHT lane ahead,
      smoothly shifts into the LEFT lane (staying inside the far-left solid
      border), passes the cone with rear-wheel clearance, and immediately
      returns to the center of the RIGHT lane ("contornando" o cone).

Uses ONLY camera BGR frames (OpenCV + NumPy) — zero simulator telemetry is
used for control.
"""
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class RightLaneConfig:
    # Canonical processing resolution
    proc_w: int = 160
    proc_h: int = 120
    # Horizon and vertical scan band (in canonical 120px height)
    horizon_y: int = 47
    y_top: int = 50
    y_bottom: int = 114
    y_step: int = 2
    # Perspective single-lane pixel width model (default Unity FOV):
    # W_lane(y) = width_slope * (y - width_y0)
    width_slope: float = 1.755
    width_y0: float = 43.7
    # Camera horizontal center (pixels in canonical 160px width)
    car_x: float = 80.0
    # Control gains
    kp_near: float = 0.76
    kp_far: float = 0.74
    kp_heading: float = 0.42
    kd_lat: float = 0.16
    # Virtual guardrail inside the right lane (fraction of half-lane width)
    guard_start: float = 0.32
    guard_gain: float = 1.25
    # Steering smoothing & limits
    steer_alpha: float = 0.62
    max_steer: float = 1.0
    # Speed / throttle policy (smooth & crisp for tight bends)
    throttle_straight: float = 0.21
    throttle_curve: float = 0.13
    throttle_sharp: float = 0.12
    # Sharp 90-deg outer wall trigger row + brief entry brake pulse with cooldown
    wall_trigger_y: int = 59
    wall_brake_frames: int = 2
    wall_brake_force: float = 0.16
    wall_brake_cooldown: int = 25
    # Cone overtaking (dodge left into left lane, then return right after clearing cone)
    avoid_cones: bool = False
    cone_trigger_base_y: int = 58
    cone_min_area: float = 45.0
    cone_pass_clear_frames: int = 10
    cone_throttle: float = 0.15
    cone_shift_left_mult: float = 1.55
    cone_return_right_mult: float = 1.48
    # Tunable HSV thresholds (defaults calibrated for DonkeySim; overridable for real cameras)
    white_v_min: int = 158
    white_s_max: int = 68
    white_rel_diff: int = 28
    white_rel_v_min: int = 115
    white_rel_s_max: int = 78
    cone_h_low_max: int = 18
    cone_h_high_min: int = 170
    cone_s_min: int = 140
    cone_v_min: int = 115
    mask_blue_signs: bool = True
    # Tunable hard proximity barrier margins (defaults calibrated for DonkeySim; softer on real LIMO 4WD)
    near_r_emerg: float = 0.20
    near_r_hard: float = 0.24
    near_r_soft: float = 0.36
    near_l_hard: float = 0.28
    near_l_soft: float = 0.40
    near_l_hard_left: float = 0.34
    near_l_soft_left: float = 0.45


@dataclass
class RowDetection:
    y: int
    xl: Optional[float]
    xr: Optional[float]
    cx: float
    width: float
    kind: str  # "both", "right_only", "right_farleft", "left_only"
    weight: float
    has_raw_xl: bool = False
    has_raw_xr: bool = False


class RightLaneController:
    def __init__(self, config: Optional[RightLaneConfig] = None):
        self.cfg = config or RightLaneConfig()
        self._k3 = np.ones((3, 3), np.uint8)
        self._k5v = np.ones((5, 1), np.uint8)
        self._k7 = np.ones((7, 7), np.uint8)
        self._k11 = np.ones((11, 11), np.uint8)
        self.reset()

    def reset(self):
        self.prev_bottom_cx: float = self.cfg.car_x
        self.prev_e_lat: float = 0.0
        self.prev_steer: float = 0.0
        self.prev_time: Optional[float] = None
        self.width_scale: float = 1.0
        self.lost_frames: int = 0
        self.curve_turn_dir: float = 0.0
        self.curve_hold_frames: int = 0
        self.wall_streak: int = 0
        self.wall_cooldown: int = 0
        self.wrong_lane_streak: int = 0
        self.right_lane_confirm_streak: int = 0
        self.in_left_lane_latched: bool = False
        # Cone-overtake state machine: "RIGHT", "SHIFT_LEFT", "PASS_CONE", "RETURN_RIGHT"
        self.cone_state: str = "RIGHT"
        self.cone_state_frames: int = 0
        self.cone_clear_frames: int = 0
        self.cone_return_ok_frames: int = 0

    def expected_lane_width(self, y: float) -> float:
        base = max(10.0, self.cfg.width_slope * (y - self.cfg.width_y0))
        return base * self.width_scale

    def _extract_masks(self, bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h_ch, s_ch, v_ch = cv2.split(hsv)

        # Orange cones mask (bright vivid orange; rejects dark brown wood/doors in background)
        cfg = self.cfg
        orange1 = (h_ch <= cfg.cone_h_low_max) & (s_ch >= cfg.cone_s_min) & (v_ch >= cfg.cone_v_min)
        orange2 = (h_ch >= cfg.cone_h_high_min) & (s_ch >= cfg.cone_s_min) & (v_ch >= cfg.cone_v_min)
        cone_mask = ((orange1 | orange2).astype(np.uint8)) * 255
        if np.any(cone_mask):
            cone_dil = cv2.dilate(cone_mask, self._k7, iterations=1)
        else:
            cone_dil = cone_mask

        # Blue traffic signs mask (for DonkeySim urban signs; disabled on real LIMO so cool AWB floor never erases lanes)
        if cfg.mask_blue_signs:
            blue_sign = ((h_ch >= 95) & (h_ch <= 138) & (s_ch >= 70) & (v_ch >= 50)).astype(np.uint8) * 255
            if np.any(blue_sign):
                sign_dil = cv2.dilate(blue_sign, self._k11, iterations=2)
            else:
                sign_dil = blue_sign
        else:
            sign_dil = None

        # White lane markings: bright & low saturation OR strong horizontal local contrast
        blur_h = cv2.GaussianBlur(gray, (21, 1), 0)
        local_diff = gray.astype(np.int16) - blur_h.astype(np.int16)

        white_abs = (v_ch >= cfg.white_v_min) & (s_ch <= cfg.white_s_max)
        white_rel = (local_diff >= cfg.white_rel_diff) & (v_ch >= cfg.white_rel_v_min) & (s_ch <= cfg.white_rel_s_max)
        valid_mask = (white_abs | white_rel) & (cone_dil == 0)
        if sign_dil is not None:
            valid_mask &= (sign_dil == 0)
        white = valid_mask.astype(np.uint8) * 255
        white[: self.cfg.horizon_y, :] = 0
        return white, cone_mask

    @staticmethod
    def _row_runs(row_mask: np.ndarray) -> List[Tuple[float, int, int, int]]:
        """Return contiguous white runs (center_x, width, x0, x1) in a row (fast, zero np.split)."""
        nz = np.flatnonzero(row_mask)
        n = nz.size
        if n == 0:
            return []
        if n == 1:
            x = int(nz[0])
            return [(float(x), 1, x, x)]
        breaks = np.flatnonzero(np.diff(nz) > 1)
        if breaks.size == 0:
            x0 = int(nz[0])
            x1 = int(nz[-1])
            return [(0.5 * (x0 + x1), x1 - x0 + 1, x0, x1)]
        starts = np.empty(breaks.size + 1, dtype=np.intp)
        ends = np.empty(breaks.size + 1, dtype=np.intp)
        starts[0] = nz[0]
        starts[1:] = nz[breaks + 1]
        ends[:-1] = nz[breaks]
        ends[-1] = nz[-1]
        return [
            (0.5 * (x0 + x1), x1 - x0 + 1, x0, x1)
            for x0, x1 in zip(starts.tolist(), ends.tolist())
        ]

    @staticmethod
    def _is_zebra_row(runs: List[Tuple[float, int, int, int]], w_exp: float, center_only: bool = True) -> bool:
        """Detect crosswalk stripes: >= 3 closely spaced bars (optionally restricted to central corridor)."""
        if center_only:
            xs = [cx for cx, w, _, _ in runs if w >= 2 and 42.0 <= cx <= 118.0]
        else:
            xs = [cx for cx, w, _, _ in runs if w >= 2]
        if len(xs) >= 3:
            close_gaps = sum(1 for i in range(len(xs) - 1) if (xs[i + 1] - xs[i]) < 0.55 * w_exp)
            if close_gaps >= 2:
                return True
        return False

    def _detect_cones(self, cone_mask: np.ndarray, detections: List[RowDetection], wrong_lane: bool) -> Dict:
        """Find orange cones standing on the road and classify whether one blocks our RIGHT or LEFT lane."""
        cfg = self.cfg
        if not cfg.avoid_cones or not np.any(cone_mask):
            return {"blocking_cone": None, "passing_cone": None, "left_lane_cone": None, "all_cones": []}

        # Clean small noise specks and merge cone body with its base
        cleaned = cv2.morphologyEx(cone_mask, cv2.MORPH_CLOSE, self._k3)
        cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        def lane_ref_at(y_val: int) -> Tuple[float, float, float, float]:
            """Return (lane_cx, lane_w, xl_ref, xr_ref) at y_val using tracked lane geometry."""
            y_clamped = int(np.clip(y_val, cfg.y_top, cfg.y_bottom))
            if detections:
                nearest = min(detections, key=lambda d: abs(d.y - y_clamped))
                lane_w = max(12.0, nearest.width)
                lane_cx = nearest.cx
                # If cone base is slightly above the topmost detection, linearly extrapolate curve trend
                if y_clamped < nearest.y and len(detections) >= 3:
                    top_dets = sorted(detections, key=lambda d: d.y)[:4]
                    dy_span = float(top_dets[-1].y - top_dets[0].y)
                    if dy_span >= 4.0:
                        slope_cx = (top_dets[0].cx - top_dets[-1].cx) / dy_span
                        extrap = float(np.clip((nearest.y - y_clamped) * slope_cx, -20.0, 20.0))
                        lane_cx = float(np.clip(lane_cx + extrap, 8.0, cfg.proc_w - 8.0))
                        lane_w = max(12.0, self.expected_lane_width(y_clamped))
                        xl_ref = lane_cx - 0.50 * lane_w
                        xr_ref = lane_cx + 0.50 * lane_w
                        return lane_cx, lane_w, xl_ref, xr_ref
                xl_ref = nearest.xl if nearest.xl is not None else (lane_cx - 0.50 * lane_w)
                xr_ref = nearest.xr if nearest.xr is not None else (lane_cx + 0.50 * lane_w)
                return lane_cx, lane_w, xl_ref, xr_ref
            lane_w = self.expected_lane_width(y_clamped)
            return cfg.car_x, lane_w, cfg.car_x - 0.50 * lane_w, cfg.car_x + 0.50 * lane_w

        all_cones = []
        blocking = None
        passing = None
        left_lane_cone = None

        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < cfg.cone_min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            base_y = y + h
            cx = x + 0.5 * w
            # Cone base MUST sit on the road below horizon (reject room/ceiling orange blobs)
            if base_y < cfg.horizon_y + 5:
                continue
            # Cones are roughly vertical/conical (reject wide flat background reflections)
            if h < 9 or (w > h * 2.2 and base_y < 95):
                continue

            lane_cx, lane_w, xl_ref, xr_ref = lane_ref_at(base_y)

            if wrong_lane:
                # Car is in the LEFT lane: tracked [xl_ref, xr_ref] is the LEFT lane;
                # dashed center divider is at xr_ref, and RIGHT lane is [xr_ref, xr_ref + lane_w].
                in_right_lane = (xr_ref - 0.04 * lane_w) <= cx <= (xr_ref + 1.15 * lane_w)
                in_left_lane_c = (xl_ref - 0.15 * lane_w) <= cx <= (xr_ref - 0.06 * lane_w)
            else:
                # Car is in the RIGHT lane: tracked [xl_ref, xr_ref] is the RIGHT lane;
                # dashed center divider is at xl_ref. Strictly require cone to be RIGHT of xl_ref
                # so cones standing in the LEFT lane NEVER trigger SHIFT_LEFT!
                min_rx = max(xl_ref + 0.04 * lane_w, lane_cx - 0.40 * lane_w)
                max_rx = min(xr_ref + 0.22 * lane_w, lane_cx + 0.65 * lane_w)
                in_right_lane = min_rx <= cx <= max_rx
                in_left_lane_c = (xl_ref - 1.15 * lane_w) <= cx <= (xl_ref - 0.04 * lane_w)

            info = {
                "x": x, "y": y, "w": w, "h": h,
                "cx": cx, "base_y": base_y, "area": area,
                "in_right_lane": in_right_lane,
                "in_left_lane": in_left_lane_c,
            }
            all_cones.append(info)

            # Blocking cone: standing ahead inside the RIGHT lane within trigger range
            max_blk_cx = 145.0 if wrong_lane else 135.0
            if in_right_lane and base_y >= cfg.cone_trigger_base_y and (25.0 <= cx <= max_blk_cx):
                if blocking is None or base_y > blocking["base_y"]:
                    blocking = info

            # Passing cone: RIGHT-lane cone still visible on our right flank while overtaking.
            # While actively in SHIFT_LEFT or PASS_CONE, any close cone on our right flank (cx >= car_x + 12)
            # is ALWAYS a passing cone (never a left_lane_cone), even if the white-line tracker momentarily
            # locks onto the right lane before in_left_lane unlatches.
            pass_min_y = max(cfg.horizon_y + 8, cfg.cone_trigger_base_y - 2)
            flank_right = (self.cone_state in ("SHIFT_LEFT", "PASS_CONE")) and (cx >= cfg.car_x + 12.0) and (base_y >= pass_min_y + 2)
            if wrong_lane:
                is_passing = (in_right_lane and base_y >= pass_min_y and (cx >= cfg.car_x + 2.0)) or flank_right
            else:
                is_passing = (
                    (in_right_lane or flank_right)
                    and (flank_right or not in_left_lane_c)
                    and base_y >= pass_min_y
                    and (cx >= cfg.car_x - 10.0)
                )
            if is_passing:
                if passing is None or base_y > passing["base_y"]:
                    passing = info

            # Cone standing strictly ahead/left inside the LEFT lane (never a cone on our right flank!)
            if in_left_lane_c and not is_passing and base_y >= pass_min_y and (cx <= cfg.car_x + 12.0):
                if left_lane_cone is None or base_y > left_lane_cone["base_y"]:
                    left_lane_cone = info

        return {
            "blocking_cone": blocking,
            "passing_cone": passing,
            "left_lane_cone": left_lane_cone,
            "all_cones": all_cones,
        }

    def detect_lane(self, bgr: np.ndarray) -> Dict:
        cfg = self.cfg
        if bgr.shape[1] != cfg.proc_w or bgr.shape[0] != cfg.proc_h:
            frame = cv2.resize(bgr, (cfg.proc_w, cfg.proc_h), interpolation=cv2.INTER_AREA)
        else:
            frame = bgr

        white, cone_mask = self._extract_masks(frame)

        ys = list(range(cfg.y_bottom, cfg.y_top - 1, -cfg.y_step))
        row_runs: Dict[int, List[Tuple[float, int, int, int]]] = {}
        raw_zebra = set()
        for y in ys:
            w_exp = self.expected_lane_width(y)
            runs = self._row_runs(white[y])
            row_runs[y] = runs
            if self._is_zebra_row(runs, w_exp, center_only=True):
                raw_zebra.add(y)

        # Expand zebra rows by +-4px, and mark horizontal stop bars adjacent to central zebras
        zebra_rows = set()
        if raw_zebra:
            for y in raw_zebra:
                for dy in (-4, -2, 0, 2, 4):
                    zebra_rows.add(y + dy)
            for y in ys:
                if y in zebra_rows:
                    continue
                w_exp = self.expected_lane_width(y)
                has_wide = any(w >= max(16, int(round(0.32 * w_exp))) for _, w, _, _ in row_runs[y])
                if has_wide and any((y + dy) in raw_zebra for dy in range(-20, 22, 2)):
                    for dy in (-2, 0, 2):
                        zebra_rows.add(y + dy)

        # Detect sharp 90-degree curve / T-junction outer boundary ahead (5px vertical band via single C++ dilate)
        curve_wall_y: Optional[int] = None
        curve_wall_dir: float = 0.0
        if len(raw_zebra) < 3:
            white_band5 = cv2.dilate(white, self._k5v)
            min_wall_y = max(cfg.y_top + 2, cfg.wall_trigger_y - 1)
            for y in range(cfg.y_bottom - 4, min_wall_y, -cfg.y_step):
                if zebra_rows and (y in zebra_rows or any((y + dy) in raw_zebra for dy in range(-14, 16, 2))):
                    continue
                band = white_band5[y]
                if int(np.count_nonzero(band)) < 24:
                    continue
                w_exp = self.expected_lane_width(y)
                band_runs = self._row_runs(band)
                if self._is_zebra_row(band_runs, w_exp, center_only=True):
                    continue
                for cx_r, w_r, x0, x1 in band_runs:
                    if w_r >= max(24, int(round(0.45 * w_exp))) and x0 <= cfg.car_x + 28 and x1 >= cfg.car_x - 28:
                        curve_wall_y = y
                        free_l_vals = []
                        free_r_vals = []
                        cx_i = int(round(cfg.car_x))
                        for yy in range(min(cfg.y_bottom, y + 6), min(cfg.proc_h - 2, y + 42), 2):
                            row = white[yy]
                            l_hits = np.flatnonzero(row[:cx_i])
                            free_l_vals.append(cx_i - int(l_hits[-1]) if l_hits.size else cx_i)
                            r_hits = np.flatnonzero(row[cx_i:])
                            free_r_vals.append(int(r_hits[0]) if r_hits.size else (cfg.proc_w - cx_i))
                        mean_l = float(np.mean(free_l_vals)) if free_l_vals else 0.0
                        mean_r = float(np.mean(free_r_vals)) if free_r_vals else 0.0
                        curve_wall_dir = -1.0 if mean_l >= mean_r else 1.0
                        break
                if curve_wall_y is not None:
                    break

        detections: List[RowDetection] = []
        search_x = float(np.clip(self.prev_bottom_cx, 16.0, cfg.proc_w - 16.0))
        prev_xr: Optional[float] = None
        prev_xl: Optional[float] = None
        width_ratios: List[float] = []

        for y in ys:
            if y in zebra_rows:
                continue
            if curve_wall_y is not None and y < curve_wall_y:
                break
            w_exp = self.expected_lane_width(y)
            max_seg_w = max(10, int(round(0.34 * w_exp)))
            segs: List[Tuple[float, int]] = []
            for cx_r, w_r, x0, x1 in row_runs[y]:
                if 1 <= w_r <= max_seg_w:
                    segs.append((cx_r, w_r))
                elif prev_xr is not None and abs(x1 - prev_xr) <= 22:
                    segs.append((float(x0 + min(w_r * 0.25, 8.0)), w_r))
            if not segs:
                continue

            r_min = max(0.0, search_x - 0.15 * w_exp)
            r_max = min(float(cfg.proc_w - 1), search_x + 1.05 * w_exp)
            right_cands = [sx for sx, _ in segs if r_min <= sx <= r_max]

            xr: Optional[float] = None
            if right_cands:
                if prev_xr is not None:
                    near_prev = [sx for sx in right_cands if -max(18.0, 0.55 * w_exp) <= (sx - prev_xr) <= max(12.0, 0.35 * w_exp)]
                    if near_prev:
                        xr = min(near_prev, key=lambda sx: abs(sx - prev_xr))
                if xr is None and prev_xr is None:
                    exp_r = search_x + 0.5 * w_exp
                    above = [sx for sx in right_cands if sx >= search_x]
                    pool = above if above else right_cands
                    xr = min(pool, key=lambda sx: abs(sx - exp_r))

            l_min = max(0.0, search_x - 1.05 * w_exp)
            l_max = min(float(cfg.proc_w - 1), search_x + 0.15 * w_exp)
            left_cands = [sx for sx, _ in segs if l_min <= sx <= l_max and (xr is None or sx < xr - 0.50 * w_exp)]

            xl: Optional[float] = None
            if left_cands:
                if prev_xl is not None:
                    near_prev = [sx for sx in left_cands if abs(sx - prev_xl) <= max(14.0, 0.42 * w_exp)]
                    if near_prev:
                        xl = min(near_prev, key=lambda sx: abs(sx - prev_xl))
                if xl is None:
                    exp_l = (xr - w_exp) if xr is not None else (search_x - 0.5 * w_exp)
                    xl = min(left_cands, key=lambda sx: abs(sx - exp_l))

            det: Optional[RowDetection] = None
            if xr is not None and xl is not None:
                span = xr - xl
                if 0.65 * w_exp <= span <= 1.35 * w_exp:
                    cx = 0.5 * (xl + xr)
                    det = RowDetection(y=y, xl=xl, xr=xr, cx=cx, width=span, kind="both", weight=1.0, has_raw_xl=True, has_raw_xr=True)
                    width_ratios.append(span / max(10.0, cfg.width_slope * (y - cfg.width_y0)))
                elif 1.65 * w_exp <= span <= 2.35 * w_exp:
                    est_w = 0.5 * span
                    cx = xr - 0.5 * est_w
                    det = RowDetection(y=y, xl=xr - est_w, xr=xr, cx=cx, width=est_w, kind="right_farleft", weight=0.90, has_raw_xl=False, has_raw_xr=True)
                else:
                    cx = xr - 0.5 * w_exp
                    det = RowDetection(y=y, xl=None, xr=xr, cx=cx, width=w_exp, kind="right_only", weight=0.80, has_raw_xl=False, has_raw_xr=True)
            elif xr is not None:
                far_left = [sx for sx, _ in segs if (1.65 * w_exp) <= (xr - sx) <= (2.35 * w_exp)]
                if far_left:
                    fl = min(far_left, key=lambda sx: abs((xr - sx) - 2.0 * w_exp))
                    est_w = 0.5 * (xr - fl)
                    cx = xr - 0.5 * est_w
                    det = RowDetection(y=y, xl=xr - est_w, xr=xr, cx=cx, width=est_w, kind="right_farleft", weight=0.90, has_raw_xl=False, has_raw_xr=True)
                else:
                    cx = xr - 0.5 * w_exp
                    det = RowDetection(y=y, xl=None, xr=xr, cx=cx, width=w_exp, kind="right_only", weight=0.80, has_raw_xl=False, has_raw_xr=True)
            elif xl is not None:
                cand_cx = xl + 0.5 * w_exp
                if abs(cand_cx - search_x) <= max(14.0, 0.45 * w_exp):
                    det = RowDetection(y=y, xl=xl, xr=None, cx=cand_cx, width=w_exp, kind="left_only", weight=0.60, has_raw_xl=True, has_raw_xr=False)

            if det is not None:
                jump_limit = max(12.0, 0.42 * w_exp) if (zebra_rows and det.kind in ("right_only", "left_only")) else max(18.0, 0.58 * w_exp)
                if abs(det.cx - search_x) > jump_limit:
                    continue
                dx = float(np.clip(det.cx - search_x, -14.0, 14.0))
                search_x = float(np.clip(search_x + dx, 6.0, cfg.proc_w - 6.0))
                if det.xr is not None:
                    prev_xr = det.xr
                if det.xl is not None:
                    prev_xl = det.xl
                detections.append(det)

        if len(width_ratios) >= 4:
            med_ratio = float(np.median(width_ratios))
            if 0.85 <= med_ratio <= 1.18:
                self.width_scale = 0.94 * self.width_scale + 0.06 * med_ratio

        # Lane polarity using BOTH fill ratio and span continuity (solid vs dashed!):
        # A SOLID line has high fill within its visible y-span and 0 internal gaps
        # (even when curving out the side of the frame!).
        # A DASHED line has internal black gaps (>= 6 px) or low span fill.
        wrong_lane = False
        right_lane_confirmed = False
        xr_is_solid = False
        xl_is_solid = False
        xl_fill = 0.0
        xr_fill = 0.0
        if len(detections) >= 6 and len(raw_zebra) == 0:
            n_tot = len(detections)
            xl_ys = sorted(d.y for d in detections if d.has_raw_xl)
            xr_ys = sorted(d.y for d in detections if d.has_raw_xr)
            xl_fill = len(xl_ys) / n_tot
            xr_fill = len(xr_ys) / n_tot

            def _span_stats(ys: List[int]) -> Tuple[float, int]:
                if len(ys) < 4:
                    return 0.0, 0
                exp_n = max(1, (ys[-1] - ys[0]) // 2 + 1)
                sfill = len(ys) / exp_n
                gaps = sum(1 for a, b in zip(ys, ys[1:]) if (b - a) >= 6)
                return sfill, gaps

            xl_sfill, xl_gaps = _span_stats(xl_ys)
            xr_sfill, xr_gaps = _span_stats(xr_ys)

            xl_span_px = (xl_ys[-1] - xl_ys[0]) if len(xl_ys) >= 2 else 0
            xr_span_px = (xr_ys[-1] - xr_ys[0]) if len(xr_ys) >= 2 else 0

            xl_solid_cont = (
                xl_span_px >= 32
                and (
                    (len(xl_ys) >= 12 and xl_sfill >= 0.84 and xl_gaps == 0)
                    or (len(xl_ys) >= 18 and xl_sfill >= 0.86 and xl_gaps <= 1)
                )
            )
            xr_solid_cont = (
                xr_span_px >= 32
                and (
                    (len(xr_ys) >= 12 and xr_sfill >= 0.84 and xr_gaps == 0)
                    or (len(xr_ys) >= 18 and xr_sfill >= 0.86 and xr_gaps <= 1)
                )
            )
            xl_dashed = (xl_gaps >= 1 and xl_sfill <= 0.78) or (xl_fill <= 0.52)
            xr_dashed = (xr_gaps >= 1 and xr_sfill <= 0.78) or (xr_fill <= 0.52)

            if (xl_solid_cont and xr_dashed) or (
                not xl_dashed and len(detections) >= 8 and xl_fill >= 0.70 and xr_fill <= 0.58
            ):
                wrong_lane = True
            if (xl_solid_cont and not xr_solid_cont) or (
                not xl_dashed and xl_span_px >= 30 and xl_fill >= 0.72 and xl_fill >= xr_fill + 0.12
            ):
                xl_is_solid = True
            if (not xr_dashed) and (
                (xr_solid_cont and xl_dashed)
                or (xr_solid_cont and len(detections) >= 14 and not xl_solid_cont)
                or (xr_gaps == 0 and xr_span_px >= 34 and xr_sfill >= 0.82 and xr_fill >= 0.68 and xr_fill >= xl_fill + 0.08)
            ):
                xr_is_solid = True
                right_lane_confirmed = True

        cone_info = self._detect_cones(cone_mask, detections, wrong_lane or self.in_left_lane_latched)

        return {
            "frame": frame,
            "white_mask": white,
            "cone_mask": cone_mask,
            "detections": detections,
            "row_runs": row_runs,
            "zebra_count": len(raw_zebra),
            "curve_wall_y": curve_wall_y,
            "curve_wall_dir": curve_wall_dir,
            "wrong_lane": wrong_lane,
            "right_lane_confirmed": right_lane_confirmed,
            "xr_is_solid": xr_is_solid,
            "xl_is_solid": xl_is_solid,
            "xl_fill": xl_fill,
            "xr_fill": xr_fill,
            "blocking_cone": cone_info["blocking_cone"],
            "passing_cone": cone_info["passing_cone"],
            "left_lane_cone": cone_info["left_lane_cone"],
            "all_cones": cone_info["all_cones"],
        }

    def _build_adjacent_lane(
        self,
        dets: List[RowDetection],
        row_runs: Dict[int, List[Tuple[float, int, int, int]]],
        direction: int,
    ) -> List[RowDetection]:
        """Project the real adjacent lane centerline (direction=-1: LEFT lane, +1: RIGHT lane).

        Uses the actual far-left / far-right solid outer white border from row_runs whenever
        visible in the camera frame, falling back to exact lane-width mirroring across the
        dashed center divider where the outer line exits the frame edge.
        """
        adj_dets: List[RowDetection] = []
        for d in dets:
            w_exp = max(10.0, d.width)
            max_seg_w = max(10, int(round(0.36 * w_exp)))
            runs = row_runs.get(d.y, ())
            if direction < 0:
                # Target = LEFT lane; its right boundary is the dashed center divider
                adj_xr = d.xl if d.xl is not None else (d.cx - 0.5 * w_exp)
                cands = [
                    cx_r
                    for cx_r, w_r, _, _ in runs
                    if 1 <= w_r <= max_seg_w and (adj_xr - 1.38 * w_exp) <= cx_r <= (adj_xr - 0.62 * w_exp)
                ]
                if cands:
                    fl = min(cands, key=lambda sx: abs((adj_xr - sx) - w_exp))
                    adj_w = adj_xr - fl
                    adj_cx = 0.5 * (fl + adj_xr)
                    adj_dets.append(
                        RowDetection(
                            y=d.y,
                            xl=fl,
                            xr=adj_xr,
                            cx=adj_cx,
                            width=adj_w,
                            kind="adj_left",
                            weight=1.0,
                            has_raw_xl=True,
                            has_raw_xr=d.has_raw_xl,
                        )
                    )
                else:
                    adj_dets.append(
                        RowDetection(
                            y=d.y,
                            xl=None,
                            xr=adj_xr,
                            cx=adj_xr - 0.5 * w_exp,
                            width=w_exp,
                            kind="adj_left_est",
                            weight=0.80,
                            has_raw_xl=False,
                            has_raw_xr=d.has_raw_xl,
                        )
                    )
            else:
                # Target = RIGHT lane; its left boundary is the dashed center divider
                adj_xl = d.xr if d.xr is not None else (d.cx + 0.5 * w_exp)
                cands = [
                    cx_r
                    for cx_r, w_r, _, _ in runs
                    if 1 <= w_r <= max_seg_w and (adj_xl + 0.62 * w_exp) <= cx_r <= (adj_xl + 1.38 * w_exp)
                ]
                if cands:
                    fr = min(cands, key=lambda sx: abs((sx - adj_xl) - w_exp))
                    adj_w = fr - adj_xl
                    adj_cx = 0.5 * (adj_xl + fr)
                    adj_dets.append(
                        RowDetection(
                            y=d.y,
                            xl=adj_xl,
                            xr=fr,
                            cx=adj_cx,
                            width=adj_w,
                            kind="adj_right",
                            weight=1.0,
                            has_raw_xl=d.has_raw_xr,
                            has_raw_xr=True,
                        )
                    )
                else:
                    adj_dets.append(
                        RowDetection(
                            y=d.y,
                            xl=adj_xl,
                            xr=None,
                            cx=adj_xl + 0.5 * w_exp,
                            width=w_exp,
                            kind="adj_right_est",
                            weight=0.80,
                            has_raw_xl=d.has_raw_xr,
                            has_raw_xr=False,
                        )
                    )
        return adj_dets

    def _update_cone_state(self, det_res: Dict, in_left_lane: bool):
        """Update 4-state overtaking machine: RIGHT -> SHIFT_LEFT -> PASS_CONE -> RETURN_RIGHT."""
        cfg = self.cfg
        if not cfg.avoid_cones:
            self.cone_state = "RIGHT"
            return

        blocking = det_res["blocking_cone"]
        passing = det_res["passing_cone"]
        left_cone = det_res["left_lane_cone"]
        self.cone_state_frames += 1

        if self.cone_state == "RIGHT":
            if blocking is not None:
                self.cone_state = "SHIFT_LEFT"
                self.cone_state_frames = 0
                self.cone_clear_frames = 0
                self.cone_return_ok_frames = 0

        elif self.cone_state == "SHIFT_LEFT":
            # Transition to PASS_CONE once we are in the left lane OR cone is actually beside us on the right
            cone_on_right = (
                passing is not None
                and passing["base_y"] >= 76
                and passing["cx"] > (cfg.car_x + 24.0)
            )
            if in_left_lane or cone_on_right or self.cone_state_frames >= 16:
                self.cone_state = "PASS_CONE"
                self.cone_state_frames = 0
                self.cone_clear_frames = 0

        elif self.cone_state == "PASS_CONE":
            # If a cone stands ahead in the LEFT lane and NO right-flank cone is currently being passed -> vacate left lane now!
            if left_cone is not None and left_cone["base_y"] >= 60 and passing is None:
                self.cone_state = "RETURN_RIGHT"
                self.cone_state_frames = 0
                self.cone_return_ok_frames = 0
                return
            # Keep passing while any RIGHT-lane cone is still visible on our right or another blocks ahead
            if passing is not None or blocking is not None:
                self.cone_clear_frames = 0
            else:
                self.cone_clear_frames += 1
            # Once cone has exited camera view + rear-wheel clearance buffer -> return right!
            if self.cone_clear_frames >= cfg.cone_pass_clear_frames:
                self.cone_state = "RETURN_RIGHT"
                self.cone_state_frames = 0
                self.cone_return_ok_frames = 0

        elif self.cone_state == "RETURN_RIGHT":
            # Abort return if another close cone appears right ahead in the RIGHT lane
            if blocking is not None and blocking["base_y"] >= cfg.cone_trigger_base_y + 2:
                self.cone_state = "SHIFT_LEFT"
                self.cone_state_frames = 0
                self.cone_clear_frames = 0
                return
            if not in_left_lane:
                self.cone_return_ok_frames += 1
            else:
                self.cone_return_ok_frames = 0
            # Back cleanly inside the RIGHT lane (or timeout safety)
            if self.cone_return_ok_frames >= 6 or self.cone_state_frames >= 55:
                self.cone_state = "RIGHT"
                self.cone_state_frames = 0

    def step(self, bgr: np.ndarray, now: Optional[float] = None) -> Tuple[float, float, float, Dict]:
        """Compute (steering, throttle, brake, debug_info) from a BGR camera frame."""
        cfg = self.cfg
        det_res = self.detect_lane(bgr)
        dets: List[RowDetection] = det_res["detections"]
        curve_wall_y: Optional[int] = det_res["curve_wall_y"]
        curve_wall_dir: float = det_res["curve_wall_dir"]
        zebra_count: int = det_res["zebra_count"]
        wrong_lane: bool = det_res["wrong_lane"]
        n_both = sum(1 for d in dets if d.kind in ("both", "right_farleft"))

        xr_is_solid: bool = bool(det_res.get("xr_is_solid", False))
        xl_is_solid: bool = bool(det_res.get("xl_is_solid", False))
        xl_fill: float = float(det_res.get("xl_fill", 0.0))
        xr_fill: float = float(det_res.get("xr_fill", 0.0))

        overtaking_left = self.cone_state in ("SHIFT_LEFT", "PASS_CONE")
        if wrong_lane or (overtaking_left and xl_is_solid):
            self.wrong_lane_streak += 1
            self.right_lane_confirm_streak = 0
            if self.wrong_lane_streak >= (1 if overtaking_left else 2):
                self.in_left_lane_latched = True
        else:
            self.wrong_lane_streak = 0
            # Never unlatch in_left_lane while intentionally passing a cone in PASS_CONE
            if self.cone_state != "PASS_CONE" and det_res.get("right_lane_confirmed"):
                self.right_lane_confirm_streak += 1
                strong_right = (xr_fill >= 0.80 and xr_fill >= xl_fill + 0.15)
                if strong_right or self.right_lane_confirm_streak >= 2:
                    self.in_left_lane_latched = False
            else:
                self.right_lane_confirm_streak = 0

        in_left_lane = self.in_left_lane_latched
        det_res["wrong_lane"] = in_left_lane
        self._update_cone_state(det_res, in_left_lane)
        det_res["cone_state"] = self.cone_state

        if self.wall_cooldown > 0:
            self.wall_cooldown -= 1

        # Handle sharp 90-degree curve / T-junction wall appearing close ahead
        # (Suppress early wall trigger while actively passing a cone right beside our bumper!)
        passing_now = det_res.get("passing_cone")
        wall_min_y = (cfg.wall_trigger_y + 12) if (self.cone_state in ("SHIFT_LEFT", "PASS_CONE") and passing_now is not None) else cfg.wall_trigger_y
        if curve_wall_y is not None and curve_wall_y >= wall_min_y and curve_wall_dir != 0.0:
            self.wall_streak += 1
            prox = float(np.clip((curve_wall_y - (cfg.wall_trigger_y - 2.0)) / 14.0, 0.35, 1.0))
            self.curve_turn_dir = curve_wall_dir
            self.curve_hold_frames = max(self.curve_hold_frames, 10)
            steer_wall = curve_wall_dir * (0.80 + 0.20 * prox)
            steer = 0.80 * steer_wall + 0.20 * self.prev_steer
            steer = float(np.clip(steer, -cfg.max_steer, cfg.max_steer))
            self.prev_steer = steer
            self.prev_bottom_cx = float(np.clip(self.prev_bottom_cx + curve_wall_dir * 5.0, 18.0, cfg.proc_w - 18.0))
            if self.wall_streak <= cfg.wall_brake_frames and self.wall_cooldown == 0:
                throttle = 0.0
                brake = cfg.wall_brake_force
                if self.wall_streak == cfg.wall_brake_frames:
                    self.wall_cooldown = cfg.wall_brake_cooldown
            else:
                throttle = cfg.throttle_sharp
                brake = 0.0
            det_res.update(
                valid=True,
                steer=steer,
                throttle=throttle,
                brake=brake,
                e_lat=self.prev_e_lat,
                e_far=curve_wall_dir * prox,
                n_dets=len(dets),
                n_both=n_both,
                wall_active=True,
            )
            return steer, throttle, brake, det_res

        self.wall_streak = 0
        if self.curve_hold_frames > 0:
            self.curve_hold_frames -= 1

        # Whether crossing dashed center line is intentionally allowed right now.
        # NEVER allow crossing a SOLID white border on our right (xr_is_solid)!
        crossing_left_allowed = self.cone_state in ("SHIFT_LEFT", "PASS_CONE")
        crossing_right_allowed = in_left_lane and (not xr_is_solid) and self.cone_state in ("RIGHT", "RETURN_RIGHT")

        # Hard proximity emergency check on right solid border (only when NOT crossing right from left lane)
        near_xr_emerg = [((d.xr - cfg.car_x) / max(10.0, d.width)) for d in dets if d.y >= 88 and d.has_raw_xr and d.xr is not None]
        if (
            not crossing_right_allowed
            and not (self.cone_state == "RETURN_RIGHT" and in_left_lane)
            and near_xr_emerg
            and float(np.median(near_xr_emerg)) < cfg.near_r_emerg
        ):
            steer = -1.0
            self.prev_steer = steer
            throttle = cfg.throttle_sharp
            det_res.update(
                valid=True,
                steer=steer,
                throttle=throttle,
                brake=0.0,
                e_lat=self.prev_e_lat,
                e_far=-1.0,
                n_dets=len(dets),
                n_both=n_both,
                wall_active=False,
            )
            return steer, throttle, 0.0, det_res

        # Crosswalk / intersection guard
        in_crosswalk_noise = (zebra_count >= 3 and len(dets) < 12 and n_both < 5)
        if (len(dets) < 6 and n_both < 3) or in_crosswalk_noise:
            self.lost_frames += 1
            if self.cone_state == "SHIFT_LEFT":
                steer = -0.65
                throttle = cfg.cone_throttle
            elif self.cone_state == "RETURN_RIGHT":
                steer = 0.55
                throttle = cfg.cone_throttle
            elif self.curve_hold_frames > 0 and self.curve_turn_dir != 0.0 and zebra_count < 3:
                steer = float(np.clip(self.curve_turn_dir * 0.72, -cfg.max_steer, cfg.max_steer))
                throttle = cfg.throttle_sharp
            else:
                steer = float(np.clip(self.prev_steer * 0.60, -0.15, 0.15))
                throttle = 0.20 if self.lost_frames < 80 else 0.0
            self.prev_steer = steer
            brake = 0.0 if self.lost_frames < 80 else 0.3
            det_res.update(
                valid=False,
                steer=steer,
                throttle=throttle,
                brake=brake,
                e_lat=self.prev_e_lat,
                e_far=0.0,
                n_dets=len(dets),
                n_both=n_both,
                wall_active=False,
            )
            return steer, throttle, brake, det_res

        self.lost_frames = 0

        mid_y_min = cfg.horizon_y + 13
        near_dets = [d for d in dets if d.y >= 86]
        mid_dets = [d for d in dets if mid_y_min <= d.y < 86]
        far_dets = [d for d in dets if d.y < mid_y_min]

        if near_dets:
            w_sum = sum(d.weight for d in near_dets)
            cx_near = sum(d.cx * d.weight for d in near_dets) / w_sum
            w_near = sum(d.width * d.weight for d in near_dets) / w_sum
            delta_anchor = float(np.clip(cx_near - self.prev_bottom_cx, -8.0, 8.0))
            self.prev_bottom_cx = float(np.clip(self.prev_bottom_cx + 0.55 * delta_anchor, 18.0, cfg.proc_w - 18.0))
        else:
            d0 = dets[0]
            cx_near, w_near = d0.cx, d0.width
            delta_anchor = float(np.clip(cfg.car_x - self.prev_bottom_cx, -3.0, 3.0))
            self.prev_bottom_cx += delta_anchor

        look_dets = mid_dets if mid_dets else (far_dets if far_dets else near_dets)
        w_sum_f = sum(d.weight for d in look_dets)
        cx_far = sum(d.cx * d.weight for d in look_dets) / w_sum_f
        w_far = sum(d.width * d.weight for d in look_dets) / w_sum_f

        half_near = max(10.0, 0.5 * w_near)
        half_far = max(7.0, 0.5 * w_far)

        # Select active target lane:
        #   - Normal RIGHT driving: align directly to current RIGHT lane (dets).
        #   - SHIFT_LEFT / PASS_CONE (while still in RIGHT lane): target & align directly to
        #     the real LEFT lane (far-left solid border + dashed center)!
        #   - SHIFT_LEFT / PASS_CONE (once inside LEFT lane): align directly to current LEFT lane (dets).
        #   - RETURN_RIGHT (while still in LEFT lane): target & align directly to the real RIGHT lane
        #     (dashed center + far-right solid border)!
        want_adj_dir = 0
        if self.cone_state in ("SHIFT_LEFT", "PASS_CONE"):
            cone_already_right = (
                self.cone_state == "PASS_CONE"
                and passing_now is not None
                and passing_now["base_y"] >= 80
                and passing_now["x"] >= cfg.car_x + 28.0
            )
            if not (in_left_lane or xl_is_solid or cone_already_right):
                want_adj_dir = -1
        elif self.cone_state == "RETURN_RIGHT" or in_left_lane:
            if in_left_lane and not xr_is_solid:
                want_adj_dir = 1

        target_dets: List[RowDetection] = []
        if want_adj_dir != 0:
            target_dets = self._build_adjacent_lane(dets, det_res.get("row_runs", {}), want_adj_dir)
            t_near = [d for d in target_dets if d.y >= 86]
            t_mid = [d for d in target_dets if mid_y_min <= d.y < 86]
            t_far = [d for d in target_dets if d.y < mid_y_min]
            if t_near:
                tw_s = sum(d.weight for d in t_near)
                t_cx_near = sum(d.cx * d.weight for d in t_near) / tw_s
                t_w_near = sum(d.width * d.weight for d in t_near) / tw_s
            else:
                t_cx_near, t_w_near = target_dets[0].cx, target_dets[0].width
            t_look = t_mid if t_mid else (t_far if t_far else (t_near if t_near else target_dets))
            tw_f = sum(d.weight for d in t_look)
            t_cx_far = sum(d.cx * d.weight for d in t_look) / tw_f
            t_w_far = sum(d.width * d.weight for d in t_look) / tw_f

            half_near = max(10.0, 0.5 * t_w_near)
            half_far = max(7.0, 0.5 * t_w_far)
            e_lat = (t_cx_near - cfg.car_x) / half_near
            e_far = (t_cx_far - cfg.car_x) / half_far
            heading_err = (t_cx_far - t_cx_near) / half_near
            # Smoothly guide lane-tracker anchor toward the adjacent lane as we cross the dashed line
            nudge = float(np.clip(t_cx_near - self.prev_bottom_cx, -4.0, 4.0))
            self.prev_bottom_cx = float(np.clip(self.prev_bottom_cx + nudge, cfg.car_x - 28.0, cfg.car_x + 28.0))
        else:
            e_lat = (cx_near - cfg.car_x) / half_near
            e_far = (cx_far - cfg.car_x) / half_far
            heading_err = (cx_far - cx_near) / half_near
        det_res["target_dets"] = target_dets

        if now is not None and self.prev_time is not None and (now - self.prev_time) > 1e-3:
            dt = min(0.2, now - self.prev_time)
            de_lat = float(np.clip((e_lat - self.prev_e_lat) / dt, -6.0, 6.0))
        else:
            de_lat = float(np.clip(e_lat - self.prev_e_lat, -1.0, 1.0)) * 20.0
        self.prev_time = now
        self.prev_e_lat = e_lat

        raw_steer = (
            cfg.kp_near * e_lat
            + cfg.kp_far * e_far
            + cfg.kp_heading * heading_err
            + cfg.kd_lat * (de_lat * 0.05)
        )

        # Smooth lane-change cap: prevent violent differential spin-outs when dodging/returning!
        if self.cone_state == "SHIFT_LEFT" and not in_left_lane:
            raw_steer = float(np.clip(raw_steer, -0.58, 0.45))
        elif self.cone_state == "RETURN_RIGHT" and in_left_lane:
            raw_steer = float(np.clip(raw_steer, -0.35, 0.68))

        # Virtual guardrail (only against active lane boundaries)
        if abs(e_lat) > cfg.guard_start and self.cone_state == "RIGHT" and not in_left_lane:
            excess = abs(e_lat) - cfg.guard_start
            guard = math.copysign(cfg.guard_gain * (excess + excess * excess), e_lat)
            raw_steer += guard

        # Hard proximity barriers:
        #   - When in RIGHT lane (normal): protect BOTH solid right border (xr) and dashed center line (xl).
        #   - When in LEFT lane (PASS_CONE / SHIFT_LEFT with in_left_lane): protect FAR-LEFT solid border (xl)!
        #   - When shifting left from right lane: allow crossing xl (dashed), still protect xr (solid right)!
        #   - When returning right from left lane: allow crossing xr (dashed), still protect xl (solid far-left)!
        near_xr = [((d.xr - cfg.car_x) / max(10.0, d.width)) for d in near_dets if d.has_raw_xr and d.xr is not None]
        near_xl = [((cfg.car_x - d.xl) / max(10.0, d.width)) for d in near_dets if d.has_raw_xl and d.xl is not None]

        # When targeting the adjacent lane, ALSO protect its real outer solid border immediately!
        if want_adj_dir < 0 and target_dets:
            adj_far_xl = [
                ((cfg.car_x - d.xl) / max(10.0, d.width))
                for d in target_dets
                if d.y >= 80 and d.has_raw_xl and d.xl is not None
            ]
            if adj_far_xl:
                min_adj_l = float(np.median(adj_far_xl))
                if min_adj_l < cfg.near_l_hard_left:
                    raw_steer = max(raw_steer, 0.90)
                elif min_adj_l < cfg.near_l_soft_left:
                    raw_steer = max(raw_steer, 0.65)
        elif want_adj_dir > 0 and target_dets:
            adj_far_xr = [
                ((d.xr - cfg.car_x) / max(10.0, d.width))
                for d in target_dets
                if d.y >= 80 and d.has_raw_xr and d.xr is not None
            ]
            if adj_far_xr:
                min_adj_r = float(np.median(adj_far_xr))
                if min_adj_r < cfg.near_r_hard:
                    raw_steer = min(raw_steer, -0.90)
                elif min_adj_r < cfg.near_r_soft:
                    raw_steer = min(raw_steer, -0.65)

        if near_xr and not crossing_right_allowed:
            min_r_margin = float(np.median(near_xr))
            if min_r_margin < cfg.near_r_hard:
                raw_steer = min(raw_steer, -1.0)
            elif min_r_margin < cfg.near_r_soft:
                raw_steer = min(raw_steer, -0.78)

        # Protect xl whenever it's a SOLID far-left border (in_left_lane or xl_is_solid) OR normal RIGHT_LANE driving
        left_border_solid = in_left_lane or xl_is_solid
        protect_left = left_border_solid or (not crossing_left_allowed)
        if near_xl and protect_left:
            min_l_margin = float(np.median(near_xl))
            hard_l = cfg.near_l_hard_left if left_border_solid else cfg.near_l_hard
            soft_l = cfg.near_l_soft_left if left_border_solid else cfg.near_l_soft
            if min_l_margin < hard_l:
                raw_steer = max(raw_steer, 1.0)
            elif min_l_margin < soft_l:
                raw_steer = max(raw_steer, 0.80)

        # Direct visual clearance repulsion if a cone is close right in front of the bumper!
        blocking = det_res["blocking_cone"]
        left_cone = det_res["left_lane_cone"]
        repel_y = cfg.cone_trigger_base_y + 10
        if cfg.avoid_cones and blocking is not None:
            cone_left_edge = blocking["x"]
            pinned_left = left_border_solid and bool(near_xl) and float(np.median(near_xl)) < 0.34
            if not left_border_solid and blocking["base_y"] >= repel_y and cone_left_edge < cfg.car_x + 20.0:
                raw_steer = min(raw_steer, -0.62)
            elif left_border_solid and blocking["base_y"] >= (repel_y + 10) and cone_left_edge < cfg.car_x + 10.0 and not pinned_left:
                raw_steer = min(raw_steer, -0.55)
        if cfg.avoid_cones and in_left_lane and left_cone is not None and self.cone_state in ("RETURN_RIGHT", "RIGHT"):
            if left_cone["base_y"] >= repel_y and (left_cone["x"] + left_cone["w"]) > cfg.car_x - 20.0:
                raw_steer = max(raw_steer, 0.65)

        raw_steer = float(np.clip(raw_steer, -cfg.max_steer, cfg.max_steer))
        steer = cfg.steer_alpha * raw_steer + (1.0 - cfg.steer_alpha) * self.prev_steer
        steer = float(np.clip(steer, -cfg.max_steer, cfg.max_steer))
        self.prev_steer = steer

        turn_mag = max(abs(steer), abs(e_far) * 0.80)
        if self.cone_state != "RIGHT":
            throttle = min(cfg.cone_throttle, cfg.throttle_curve if turn_mag >= 0.45 else cfg.cone_throttle)
        elif turn_mag >= 0.50:
            throttle = cfg.throttle_sharp
        elif turn_mag >= 0.22:
            t = (turn_mag - 0.22) / 0.28
            throttle = cfg.throttle_straight * (1.0 - t) + cfg.throttle_curve * t
        else:
            throttle = cfg.throttle_straight

        det_res.update(
            valid=True,
            steer=steer,
            throttle=throttle,
            brake=0.0,
            e_lat=e_lat,
            e_far=e_far,
            heading_err=heading_err,
            cx_near=cx_near,
            cx_far=cx_far,
            n_dets=len(dets),
            n_both=n_both,
            wall_active=False,
        )
        return steer, throttle, 0.0, det_res

    def render_debug(self, debug_info: Dict) -> np.ndarray:
        vis = debug_info["frame"].copy()
        h, w = vis.shape[:2]
        cv2.line(vis, (0, self.cfg.horizon_y), (w, self.cfg.horizon_y), (80, 80, 80), 1)
        cx_car = int(round(self.cfg.car_x))
        cv2.line(vis, (cx_car, self.cfg.y_top), (cx_car, h - 1), (255, 255, 0), 1)
        if debug_info.get("curve_wall_y") is not None:
            wy = int(debug_info["curve_wall_y"])
            cv2.line(vis, (0, wy), (w, wy), (255, 0, 255), 1)

        # Draw detected cones (orange=blocking right lane, magenta=left lane, yellow=other)
        blocking = debug_info.get("blocking_cone")
        left_cone = debug_info.get("left_lane_cone")
        for c in debug_info.get("all_cones", []):
            is_blk = blocking is not None and c["x"] == blocking["x"] and c["y"] == blocking["y"]
            is_lft = left_cone is not None and c["x"] == left_cone["x"] and c["y"] == left_cone["y"]
            color = (0, 128, 255) if is_blk else ((255, 0, 255) if is_lft else (0, 220, 255))
            cv2.rectangle(vis, (c["x"], c["y"]), (c["x"] + c["w"], c["y"] + c["h"]), color, 1)

        for d in debug_info.get("target_dets", []):
            if d.xl is not None and d.has_raw_xl:
                cv2.circle(vis, (int(round(d.xl)), d.y), 1, (255, 0, 255), -1)
            if d.xr is not None and d.has_raw_xr:
                cv2.circle(vis, (int(round(d.xr)), d.y), 1, (255, 0, 255), -1)
            cv2.circle(vis, (int(round(d.cx)), d.y), 1, (255, 80, 255), -1)

        for d in debug_info.get("detections", []):
            if d.xl is not None:
                cv2.circle(vis, (int(round(d.xl)), d.y), 1, (255, 160, 0), -1)
            if d.xr is not None:
                cv2.circle(vis, (int(round(d.xr)), d.y), 1, (0, 0, 255), -1)
            color = (0, 255, 0) if d.kind in ("both", "right_farleft") else (0, 220, 220)
            cv2.circle(vis, (int(round(d.cx)), d.y), 1, color, -1)

        vis = cv2.resize(vis, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
        state = debug_info.get("cone_state", "RIGHT")
        text1 = f"[{state}] st={debug_info.get('steer', 0):+.2f} th={debug_info.get('throttle', 0):.2f} lat={debug_info.get('e_lat', 0):+.2f}"
        flags = ""
        if debug_info.get("wall_active"):
            flags += f" W@{debug_info['curve_wall_y']}"
        if debug_info.get("wrong_lane"):
            flags += " LEFT!"
        text2 = f"far={debug_info.get('e_far', 0):+.2f} n={debug_info.get('n_dets', 0)} both={debug_info.get('n_both', 0)}{flags}"
        cv2.putText(vis, text1, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 0), 1)
        cv2.putText(vis, text2, (6, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255), 1)
        return vis
