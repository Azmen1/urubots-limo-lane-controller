#!/usr/bin/env python3
"""Script ponte (runner) para rodar o RightLaneController no AgileX LIMO real.

Usa camera USB Dabai DC1 (/dev/video0) e comunicacao UART LIMO (/dev/ttyTHS1 @ 460800)
diretamente no Python 3.8 do host (sem Docker), com suporte automatico aos dois modos
do chassi:
  - motion_mode == 1 (Ackermann, LEDs verdes): comanda (speed_mps, steering_rad)
  - motion_mode == 0 (4WD Diferencial, LEDs amarelos): comanda (speed_mps, angular_rps)

Inclui watchdog de 0.5 s, checagem de telemetria 0x211 (bateria/erros) e parada
imediata (0, 0) ao encerrar, perder camera ou detectar falha na STM32.

Modos seguros:
  --dry-run         (PADRAO) Roda camera + visao sem acionar motores.
  --capture PATH    Salva frame real + debug + mascaras branco/laranja para calibracao.
  --test-actuators  Teste curto com rodas suspensas (esq -> centro -> dir -> frente -> pare).
  --drive           Direcao autonoma real com parada de seguranca.
"""
import argparse
import dataclasses
import json
import os
import signal
import struct
import sys
import threading
import time

import cv2
import numpy as np

from right_lane_controller import RightLaneConfig, RightLaneController


DEFAULT_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "limo_lane_config.json")


def load_json_config(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_controller_config(ctrl_dict, avoid_cones_override=None):
    valid_fields = {f.name for f in dataclasses.fields(RightLaneConfig)}
    kwargs = {k: v for k, v in ctrl_dict.items() if k in valid_fields}
    if avoid_cones_override is not None:
        kwargs["avoid_cones"] = bool(avoid_cones_override)
    return RightLaneConfig(**kwargs)


def open_camera(cam_cfg):
    dev = cam_cfg.get("device", "/dev/video0")
    if isinstance(dev, str) and dev.isdigit():
        dev = int(dev)
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        raise RuntimeError("Nao foi possivel abrir a camera: %s" % (dev,))

    fourcc = cam_cfg.get("fourcc", "MJPG")
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("width", 640)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("height", 480)))
    cap.set(cv2.CAP_PROP_FPS, int(cam_cfg.get("fps", 30)))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    for _ in range(5):
        cap.read()
    return cap


class LatestFrameCamera:
    """Captura frames em thread dedicada, sempre entregando o frame mais recente sem fila/latencia."""

    def __init__(self, cam_cfg):
        self._cap = open_camera(cam_cfg)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._frame = None
        self._seq = 0
        self._ts = 0.0
        self._failed = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        fail = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                fail += 1
                if fail >= 5:
                    with self._cond:
                        self._failed = True
                        self._cond.notify_all()
                    break
                time.sleep(0.01)
                continue
            fail = 0
            now = time.monotonic()
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._ts = now
                self._cond.notify_all()

    def read_latest(self, last_seq, timeout=0.5):
        with self._cond:
            if not self._failed and self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            if self._failed or self._seq == last_seq or self._frame is None:
                return False, None, last_seq
            return True, self._frame, self._seq

    def release(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._cap.release()


class LimoChassisSession:
    """Sessao UART segura (20Hz + watchdog 0.5s) para AgileX LIMO em Ackermann (mode=1) ou 4WD (mode=0)."""

    def __init__(self, limo_cfg):
        import serial
        from limo_driver import ACKERMANN_MAX_UART_RAD, FrameParser, command_mode_frame, encode_frame

        self._encode_frame = encode_frame
        self._command_mode_frame = command_mode_frame
        self._parser = FrameParser()
        self.port_name = str(limo_cfg.get("port", "/dev/ttyTHS1"))
        self.max_speed_mps = float(limo_cfg.get("max_speed_mps", 0.30))
        self.min_speed_mps = float(limo_cfg.get("min_speed_mps", 0.16))
        self.max_steering_rad = min(float(limo_cfg.get("max_steering_rad", ACKERMANN_MAX_UART_RAD)), ACKERMANN_MAX_UART_RAD)
        self.max_angular_rps = float(limo_cfg.get("max_angular_rps", 0.78))
        self.max_angular_slew = float(limo_cfg.get("max_angular_slew_rps", 0.14))
        self.timeout_s = float(limo_cfg.get("command_timeout_s", 0.5))
        self.invert_steering = bool(limo_cfg.get("invert_steering", True))

        self._serial = serial.Serial(self.port_name, 460800, timeout=0, write_timeout=0.2, exclusive=True)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._cmd_lin = 0.0
        self._cmd_ang = 0.0
        self._cmd_st = 0.0
        self._out_ang = 0.0
        self._cmd_at = 0.0
        self._status = {}
        self._status_at = None
        self._rx_frames = 0
        self._motors = {}
        self._error = None

        self._thread = threading.Thread(target=self._io_loop, daemon=True)
        self._thread.start()

    def _pack_motion(self, lin, ang, st):
        data = struct.pack(">hhhh", int(lin * 1000), int(ang * 1000), 0, int(st * 1000))
        return self._encode_frame(0x111, data)

    def _healthy_locked(self, now):
        if self._status_at is None or (now - self._status_at) > 1.0:
            return False
        mode = self._status.get("motion_mode")
        return (
            mode in (0, 1)
            and self._status.get("control_mode") == 1
            and self._status.get("vehicle_state") == 0
            and self._status.get("error_code") == 0
        )

    def _io_loop(self):
        try:
            self._serial.write(self._command_mode_frame())
            while not self._stop.is_set():
                now = time.monotonic()
                chunk = self._serial.read(4096)
                frames = self._parser.feed(chunk) if chunk else []
                with self._lock:
                    if frames:
                        self._rx_frames += len(frames)
                    for mid, d in frames:
                        if mid == 0x211:
                            self._status.update(
                                vehicle_state=d[0],
                                control_mode=d[1],
                                battery_voltage=int.from_bytes(d[2:4], "big") / 10.0,
                                error_code=int.from_bytes(d[4:6], "big"),
                                motion_mode=d[6],
                            )
                            self._status_at = now
                        elif mid == 0x221:
                            st_u = int.from_bytes(d[6:8], "big", signed=True) / 1000.0
                            self._status.update(
                                linear_velocity_mps=int.from_bytes(d[0:2], "big", signed=True) / 1000.0,
                                angular_velocity_rps=int.from_bytes(d[2:4], "big", signed=True) / 1000.0,
                                lateral_velocity_mps=int.from_bytes(d[4:6], "big", signed=True) / 1000.0,
                                steering_feedback_uart_rad=st_u,
                                steering_inner_angle_rad=st_u * 2.47,
                            )
                        elif mid in (0x251, 0x252, 0x253, 0x254):
                            rpm = int.from_bytes(d[0:2], "big", signed=True)
                            cur = int.from_bytes(d[2:4], "big", signed=True) / 10.0
                            self._motors["M%d" % (mid - 0x250)] = (rpm, cur)

                    if not self._healthy_locked(now) or (now - self._cmd_at) > self.timeout_s:
                        lin, ang, st = 0.0, 0.0, 0.0
                        self._out_ang = 0.0
                    else:
                        lin, st = self._cmd_lin, self._cmd_st
                        # Rampa suave (slew-rate) na velocidade angular para eliminar trancos no 4WD
                        if self.max_angular_slew > 0.0:
                            diff = self._cmd_ang - self._out_ang
                            if diff > self.max_angular_slew:
                                self._out_ang += self.max_angular_slew
                            elif diff < -self.max_angular_slew:
                                self._out_ang -= self.max_angular_slew
                            else:
                                self._out_ang = self._cmd_ang
                            ang = self._out_ang
                        else:
                            ang = self._cmd_ang
                            self._out_ang = ang
                self._serial.write(self._pack_motion(lin, ang, st))
                self._stop.wait(0.05)
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
        finally:
            for _ in range(4):
                try:
                    self._serial.write(self._pack_motion(0.0, 0.0, 0.0))
                except Exception:
                    pass
                time.sleep(0.03)
            try:
                self._serial.close()
            except Exception:
                pass

    def wait_ready(self, timeout_s=3.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            st = self.get_status()
            if st["ready"]:
                return st
            time.sleep(0.1)
        return self.get_status()

    def get_status(self):
        now = time.monotonic()
        with self._lock:
            out = dict(self._status)
            out["ready"] = self._healthy_locked(now)
            out["rx_frames"] = self._rx_frames
            out["port"] = self.port_name
            out["error"] = self._error
            out["motors"] = {k: "rpm=%+d,I=%.1fA" % v for k, v in sorted(self._motors.items())}
            mode = out.get("motion_mode")
            out["mode_name"] = "Ackermann" if mode == 1 else ("4WD_Diferencial" if mode == 0 else str(mode))
            return out

    def command_control(self, speed_mps, steer_norm):
        """Envia comando normalizado (speed_mps, steer_norm [-1..+1], +1=DIREITA) no modo ativo da STM32."""
        now = time.monotonic()
        with self._lock:
            if self._error:
                raise RuntimeError("Erro serial LIMO: %s" % self._error)
            mode = self._status.get("motion_mode")
            lin = max(-self.max_speed_mps, min(self.max_speed_mps, float(speed_mps)))
            s_norm = max(-1.0, min(1.0, float(steer_norm)))
            sign = -1.0 if self.invert_steering else 1.0
            if mode == 1:
                ang = 0.0
                st = s_norm * self.max_steering_rad * sign
            else:
                ang = s_norm * self.max_angular_rps * sign
                st = 0.0
            self._cmd_lin = lin
            self._cmd_ang = ang
            self._cmd_st = st
            self._cmd_at = now
            return lin, ang, st

    def halt(self):
        with self._lock:
            self._cmd_lin = 0.0
            self._cmd_ang = 0.0
            self._cmd_st = 0.0
            self._cmd_at = 0.0

    def close(self):
        self.halt()
        self._stop.set()
        self._thread.join(timeout=1.5)


def preprocess_frame(frame, cam_cfg):
    if cam_cfg.get("flip_horizontal"):
        frame = cv2.flip(frame, 1)
    if cam_cfg.get("flip_vertical"):
        frame = cv2.flip(frame, 0)
    return frame


def render_masks_panel(info):
    frame = info["frame"]
    white = cv2.cvtColor(info["white_mask"], cv2.COLOR_GRAY2BGR)
    cone = cv2.cvtColor(info["cone_mask"], cv2.COLOR_GRAY2BGR)
    cone[:, :, 0] = 0
    cone[:, :, 1] = info["cone_mask"] // 2
    cone[:, :, 2] = info["cone_mask"]

    panel = np.hstack([frame, white, cone])
    panel = cv2.resize(panel, (panel.shape[1] * 2, panel.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    cv2.putText(panel, "RGB 160x120", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(panel, "WHITE MASK", (328, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(panel, "CONE MASK", (648, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
    return panel


def map_throttle_to_speed(throttle, brake, limo_cfg):
    max_speed = float(limo_cfg.get("max_speed_mps", 0.30))
    min_speed = float(limo_cfg.get("min_speed_mps", 0.16))
    if brake > 0.05 or throttle <= 0.01:
        return 0.0
    ratio = max(0.0, min(1.0, (throttle - 0.12) / (0.21 - 0.12)))
    return max(0.0, min(max_speed, min_speed + ratio * (max_speed - min_speed)))


def detect_finish_line(frame_160x120, finish_cfg):
    """Detecta a faixa azul transversal de chegada na parte inferior da camera (160x120)."""
    if not finish_cfg or not finish_cfg.get("enabled", True):
        return False, 0, 0
    y0 = int(finish_cfg.get("roi_y_min", 80))
    y1 = int(finish_cfg.get("roi_y_max", 118))
    x0 = int(finish_cfg.get("roi_x_min", 15))
    x1 = int(finish_cfg.get("roi_x_max", 145))
    band_bgr = frame_160x120[y0:y1, x0:x1]
    if band_bgr.size == 0:
        return False, 0, 0
    hsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV)
    h_min = int(finish_cfg.get("h_min", 100))
    h_max = int(finish_cfg.get("h_max", 130))
    s_min = int(finish_cfg.get("s_min", 135))
    v_min = int(finish_cfg.get("v_min", 85))
    blue = (hsv[:, :, 0] >= h_min) & (hsv[:, :, 0] <= h_max) & (hsv[:, :, 1] >= s_min) & (hsv[:, :, 2] >= v_min)
    col_sums = np.sum(blue, axis=0)
    hit_cols = col_sums[col_sums >= 3]
    col_hits = int(hit_cols.size)
    tot_px = int(np.sum(blue))
    min_cols = int(finish_cfg.get("min_cols", 55))
    min_px = int(finish_cfg.get("min_pixels", 400))
    max_med_h = float(finish_cfg.get("max_median_height", 18.0))
    med_h = float(np.median(hit_cols)) if col_hits > 0 else 999.0
    is_compact_band = med_h <= max_med_h
    return (col_hits >= min_cols and tot_px >= min_px and is_compact_band), col_hits, tot_px


def run_capture(cfg_data, out_path, avoid_cones_override):
    cam_cfg = cfg_data["camera"]
    finish_cfg = cfg_data.get("finish_line", {})
    ctrl_cfg = build_controller_config(cfg_data["controller"], avoid_cones_override)
    ctrl = RightLaneController(ctrl_cfg)

    cap = open_camera(cam_cfg)
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Falha ao ler frame da camera.")
        frame = preprocess_frame(frame, cam_cfg)
        steer, throttle, brake, info = ctrl.step(frame, now=time.monotonic())
        fin_hit, fin_cols, fin_px = detect_finish_line(info["frame"], finish_cfg)

        base, ext = os.path.splitext(out_path)
        if not ext:
            ext = ".jpg"
            out_path = base + ext
        debug_path = base + "_debug" + ext
        masks_path = base + "_masks" + ext

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, frame)
        vis = ctrl.render_debug(info)
        if fin_hit:
            cv2.putText(vis, "FINISH BLUE (%dc/%dpx)" % (fin_cols, fin_px), (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        cv2.imwrite(debug_path, vis)
        cv2.imwrite(masks_path, render_masks_panel(info))

        print("[capture] Frame original :", out_path, frame.shape)
        print("[capture] Debug overlay  :", debug_path)
        print("[capture] Mascaras HSV   :", masks_path)
        print(
            "[capture] Controller -> state=%s valid=%s steer=%+.2f throttle=%.2f e_lat=%+.2f n_dets=%d cones=%d finish=%s(%dc/%dpx)"
            % (
                info.get("cone_state"),
                info.get("valid"),
                steer,
                throttle,
                info.get("e_lat", 0.0),
                info.get("n_dets", 0),
                len(info.get("all_cones", [])),
                fin_hit,
                fin_cols,
                fin_px,
            )
        )
    finally:
        cap.release()


def run_test_actuators(cfg_data, speed_override):
    limo_cfg = dict(cfg_data["limo"])
    if speed_override is not None:
        limo_cfg["max_speed_mps"] = min(float(speed_override), 0.40)

    print("[test-actuators] Conectando ao chassi LIMO em %s..." % limo_cfg["port"], flush=True)
    chassis = LimoChassisSession(limo_cfg)
    try:
        status = chassis.wait_ready(timeout_s=3.0)
        print("[test-actuators] Status STM32:", json.dumps(status, indent=2), flush=True)
        if not status.get("ready"):
            print(
                "[test-actuators] ATENCAO: LIMO nao esta pronto (ready=False). "
                "Verifique: control_mode=1, vehicle_state=0, error_code=0, motion_mode em (0, 1).",
                flush=True,
            )
            return

        test_speed = min(0.18, chassis.max_speed_mps)
        # Em 4WD (mode=0), usa steer_norm=0.5 (~0.6 rad/s); em Ackermann (mode=1), steer_norm=0.7
        turn_norm = 0.70 if status.get("motion_mode") == 1 else 0.50
        steps = [
            ("VIRAR ESQUERDA (controller steer=-%.2f)" % turn_norm, 0.0,        -turn_norm, 1.1),
            ("NEUTRO / CENTRO",                                     0.0,         0.0,       0.6),
            ("VIRAR DIREITA  (controller steer=+%.2f)" % turn_norm, 0.0,        +turn_norm, 1.1),
            ("NEUTRO / CENTRO",                                     0.0,         0.0,       0.6),
            ("FRENTE LENTO   (%.2f m/s)" % test_speed,              test_speed,  0.0,       1.1),
            ("CURVA SUAVE A DIREITA (frente + dir)",                test_speed, +0.35,      1.1),
            ("PARADA TOTAL",                                        0.0,         0.0,       0.5),
        ]

        for label, spd, st_norm, dur in steps:
            t0 = time.monotonic()
            lin, ang, st = 0.0, 0.0, 0.0
            while time.monotonic() - t0 < dur:
                lin, ang, st = chassis.command_control(spd, st_norm)
                time.sleep(0.08)
            fb = chassis.get_status()
            print(
                "[test-actuators] >>> %-40s | cmd=(v=%.2f w=%+.2f st=%+.3f) | fb=(v=%+.2f w=%+.2f st=%+.3f bat=%.1fV) %s"
                % (
                    label,
                    lin, ang, st,
                    float(fb.get("linear_velocity_mps", 0.0)),
                    float(fb.get("angular_velocity_rps", 0.0)),
                    float(fb.get("steering_feedback_uart_rad", 0.0)),
                    float(fb.get("battery_voltage", 0.0)),
                    fb.get("motors", {}),
                ),
                flush=True,
            )
    finally:
        chassis.close()
        print("[test-actuators] Finalizado e motores em neutro (0, 0).", flush=True)


def run_loop(cfg_data, drive_enabled, duration_s, max_speed_override, avoid_cones_override, debug_dir, save_every, no_finish_stop=False):
    cam_cfg = cfg_data["camera"]
    limo_cfg = dict(cfg_data["limo"])
    finish_cfg = dict(cfg_data.get("finish_line", {}))
    if no_finish_stop:
        finish_cfg["enabled"] = False
    if max_speed_override is not None:
        limo_cfg["max_speed_mps"] = float(max_speed_override)

    ctrl_cfg = build_controller_config(cfg_data["controller"], avoid_cones_override)
    ctrl = RightLaneController(ctrl_cfg)

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    stop_flag = {"stop": False}

    def _on_signal(signum, _frame):
        print("\n[runner] Sinal %d recebido -> parando com seguranca..." % signum, flush=True)
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    cam = LatestFrameCamera(cam_cfg)
    chassis = None
    max_lost = int(limo_cfg.get("max_lost_frames", 12))
    fin_confirm_req = int(finish_cfg.get("confirm_frames", 2))
    fin_min_drive_s = float(finish_cfg.get("min_drive_s", 2.0))

    try:
        if drive_enabled:
            chassis = LimoChassisSession(limo_cfg)
            status = chassis.wait_ready(timeout_s=3.0)
            if not status.get("ready"):
                raise RuntimeError("LIMO nao pronto (ready=False): %s" % (status,))
            print(
                "[runner] MODO DRIVE ATIVO | modo=%s(%s) porta=%s max_v=%.2f m/s invert_steer=%s cones=%s finish_stop=%s bat=%.1fV"
                % (
                    status.get("mode_name"),
                    status.get("motion_mode"),
                    chassis.port_name,
                    chassis.max_speed_mps,
                    chassis.invert_steering,
                    ctrl_cfg.avoid_cones,
                    bool(finish_cfg.get("enabled", False)),
                    float(status.get("battery_voltage", 0.0)),
                ),
                flush=True,
            )
        else:
            print(
                "[runner] MODO DRY-RUN (motores DESLIGADOS) | camera=%s cones=%s finish_stop=%s"
                % (cam_cfg.get("device"), ctrl_cfg.avoid_cones, bool(finish_cfg.get("enabled", False))),
                flush=True,
            )

        t_start = time.monotonic()
        last_log = t_start
        frames = 0
        last_seq = 0
        cam_fail = 0
        lost_lane = 0
        finish_streak = 0

        while not stop_flag["stop"]:
            now = time.monotonic()
            elapsed = now - t_start
            if duration_s > 0 and elapsed >= duration_s:
                print("[runner] Duracao alvo (%.1fs) atingida." % duration_s, flush=True)
                break

            ok, frame, last_seq = cam.read_latest(last_seq, timeout=0.35)
            if not ok or frame is None:
                cam_fail += 1
                if chassis is not None:
                    chassis.halt()
                if cam_fail >= 3:
                    print("[runner] ERRO: perda consecutiva de frames da camera -> parada!", flush=True)
                    break
                continue
            cam_fail = 0
            frames += 1

            frame = preprocess_frame(frame, cam_cfg)
            steer, throttle, brake, info = ctrl.step(frame, now=now)

            # Deteccao da faixa azul de chegada no final da pista (ignora durante desvio de cone / AWB de cone proximo)
            close_cone = any(c.get("base_y", 0) >= 55 for c in info.get("all_cones", []))
            if info.get("cone_state") == "RIGHT" and not close_cone:
                fin_hit, fin_cols, fin_px = detect_finish_line(info["frame"], finish_cfg)
            else:
                fin_hit, fin_cols, fin_px = False, 0, 0
            if fin_hit and elapsed >= fin_min_drive_s:
                finish_streak += 1
            else:
                finish_streak = 0

            if finish_streak >= fin_confirm_req:
                post_s = float(finish_cfg.get("post_finish_drive_s", 1.4))
                post_v = float(finish_cfg.get("post_finish_speed_mps", 0.22))
                if debug_dir:
                    vis = ctrl.render_debug(info)
                    cv2.putText(vis, "CHEGADA AZUL! CRUZANDO %.1fs" % post_s, (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 0), 1)
                    cv2.imwrite(os.path.join(debug_dir, "finish_f%05d.jpg" % frames), vis)
                print(
                    "[runner] >>> FAIXA AZUL DETECTADA em t=%.2fs (cols=%d, px=%d) -> cruzando por %.2fs a %.2fm/s e parando!"
                    % (elapsed, fin_cols, fin_px, post_s, post_v),
                    flush=True,
                )
                if chassis is not None and post_s > 0.0:
                    t_fin = time.monotonic()
                    while not stop_flag["stop"] and (time.monotonic() - t_fin) < post_s:
                        chassis.command_control(post_v, 0.0)
                        time.sleep(0.05)
                if chassis is not None:
                    chassis.halt()
                print("[runner] >>> FAIXA AZUL CRUZADA -> PARADA FINAL!", flush=True)
                break

            if info.get("valid"):
                lost_lane = 0
            else:
                lost_lane += 1

            if lost_lane >= max_lost:
                speed_mps = 0.0
                steer_cmd = 0.0
                if elapsed >= 5.0 and lost_lane >= max_lost + 12:
                    if chassis is not None:
                        chassis.halt()
                    print("[runner] >>> Fim da pista detectado (sem faixas por %d frames) -> PARADA FINAL!" % lost_lane, flush=True)
                    break
            else:
                speed_mps = map_throttle_to_speed(throttle, brake, limo_cfg)
                steer_cmd = steer

            lin, ang, st_rad = speed_mps, 0.0, 0.0
            if chassis is not None:
                lin, ang, st_rad = chassis.command_control(speed_mps, steer_cmd)

            if debug_dir and save_every > 0 and (frames % save_every == 0):
                out_jpg = os.path.join(debug_dir, "f%05d.jpg" % frames)
                cv2.imwrite(out_jpg, ctrl.render_debug(info))

            if now - last_log >= 1.0:
                fps = frames / max(1e-3, elapsed)
                last_log = now
                print(
                    "[runner] t=%5.1fs fps=%4.1f state=%-12s valid=%s e_lat=%+.2f st=%+.2f -> v=%.2fm/s w=%+.2f ang=%+.3f dets=%2d cones=%d blue=%dc"
                    % (
                        elapsed,
                        fps,
                        info.get("cone_state", "RIGHT"),
                        "OK" if info.get("valid") else "NO",
                        float(info.get("e_lat", 0.0)),
                        steer,
                        lin,
                        ang,
                        st_rad,
                        int(info.get("n_dets", 0)),
                        len(info.get("all_cones", [])),
                        fin_cols,
                    ),
                    flush=True,
                )
    finally:
        if chassis is not None:
            chassis.close()
            print("[runner] Parada de seguranca enviada ao LIMO (0, 0).", flush=True)
        cam.release()
        print("[runner] Camera liberada e encerrado.", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Runner ponte RightLaneController -> AgileX LIMO (Ackermann + 4WD)")
    ap.add_argument("--config", default=DEFAULT_CFG_PATH, help="JSON de calibracao")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Roda visao sem acionar motores (padrao)")
    mode.add_argument("--capture", metavar="PATH", help="Captura 1 frame + debug + mascaras HSV")
    mode.add_argument("--test-actuators", action="store_true", help="Teste curto de direcao/motor com rodas no ar")
    mode.add_argument("--drive", action="store_true", help="Aciona motores reais do LIMO")
    ap.add_argument("--duration", type=float, default=0.0, help="Duracao maxima em segundos (0 = ate Ctrl+C)")
    ap.add_argument("--max-speed", type=float, default=None, help="Sobrescreve velocidade maxima (m/s)")
    ap.add_argument("--no-cones", action="store_true", help="Desativa desvio de cones")
    ap.add_argument("--no-finish-stop", action="store_true", help="Desativa parada na faixa azul de chegada")
    ap.add_argument("--debug-dir", default="", help="Diretorio para salvar frames de debug periodicos")
    ap.add_argument("--save-every", type=int, default=20, help="Salvar 1 frame de debug a cada N frames")
    args = ap.parse_args()

    cfg_data = load_json_config(args.config)
    avoid_override = False if args.no_cones else None

    if args.capture:
        run_capture(cfg_data, args.capture, avoid_override)
    elif args.test_actuators:
        run_test_actuators(cfg_data, args.max_speed)
    else:
        run_loop(
            cfg_data=cfg_data,
            drive_enabled=bool(args.drive),
            duration_s=args.duration,
            max_speed_override=args.max_speed,
            avoid_cones_override=avoid_override,
            debug_dir=args.debug_dir,
            save_every=args.save_every,
            no_finish_stop=bool(args.no_finish_stop),
        )


if __name__ == "__main__":
    main()
