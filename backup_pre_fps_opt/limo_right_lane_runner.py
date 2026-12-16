#!/usr/bin/env python3
"""Script ponte (runner) para rodar o RightLaneController no AgileX LIMO real.

Usa camera USB Dabai DC1 (/dev/video0) e driver UART LIMO (/dev/ttyTHS1 via
limo_driver.py / limo_bridge.py) diretamente no Python 3.8 do host (sem Docker).

Modos seguros:
  --dry-run         (PADRAO) Roda camera + visao sem acionar motores.
  --capture PATH    Salva frame real + debug + mascaras branco/laranja para calibracao.
  --test-actuators  Teste curto com rodas suspensas (esq -> centro -> dir -> frente -> pare).
  --drive           Direcao autonoma real via LimoClient com parada de seguranca.
"""
import argparse
import dataclasses
import json
import os
import signal
import sys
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

    # Descarta alguns frames iniciais para estabilizar exposicao automatica
    for _ in range(5):
        cap.read()
    return cap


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
    # Destaca mascara de cone em laranja
    cone[:, :, 0] = 0
    cone[:, :, 1] = (info["cone_mask"] // 2)
    cone[:, :, 2] = info["cone_mask"]

    panel = np.hstack([frame, white, cone])
    panel = cv2.resize(panel, (panel.shape[1] * 2, panel.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    cv2.putText(panel, "RGB 160x120", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(panel, "WHITE MASK", (328, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(panel, "CONE MASK", (648, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
    return panel


def map_control_to_limo(steer, throttle, brake, limo_cfg):
    """Converte (steer [-1..1], throttle [0..0.25], brake [0..1]) para (speed_mps, steer_rad)."""
    max_speed = float(limo_cfg.get("max_speed_mps", 0.30))
    min_speed = float(limo_cfg.get("min_speed_mps", 0.16))
    max_steer = float(limo_cfg.get("max_steering_rad", 0.19785))
    invert = bool(limo_cfg.get("invert_steering", True))

    if brake > 0.05 or throttle <= 0.01:
        speed_mps = 0.0
    else:
        # Normaliza faixa do controlador [0.12 .. 0.21] -> [min_speed .. max_speed]
        ratio = max(0.0, min(1.0, (throttle - 0.12) / (0.21 - 0.12)))
        speed_mps = min_speed + ratio * (max_speed - min_speed)
        speed_mps = max(0.0, min(max_speed, speed_mps))

    sign = -1.0 if invert else 1.0
    steer_rad = max(-1.0, min(1.0, float(steer))) * max_steer * sign
    return speed_mps, steer_rad


def make_limo_client(limo_cfg):
    from limo_driver import ACKERMANN_MAX_UART_RAD, LimoClient, normalize_limo_config

    driver_cfg = normalize_limo_config({
        "port": str(limo_cfg.get("port", "/dev/ttyTHS1")),
        "max_speed_mps": float(limo_cfg.get("max_speed_mps", 0.30)),
        "max_steering_rad": min(float(limo_cfg.get("max_steering_rad", ACKERMANN_MAX_UART_RAD)), ACKERMANN_MAX_UART_RAD),
        "command_timeout_s": float(limo_cfg.get("command_timeout_s", 0.5)),
        "invert_steering": bool(limo_cfg.get("invert_steering", True)),
    })
    return LimoClient(driver_cfg), driver_cfg


def run_capture(cfg_data, out_path, avoid_cones_override):
    cam_cfg = cfg_data["camera"]
    ctrl_cfg = build_controller_config(cfg_data["controller"], avoid_cones_override)
    ctrl = RightLaneController(ctrl_cfg)

    cap = open_camera(cam_cfg)
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Falha ao ler frame da camera.")
        frame = preprocess_frame(frame, cam_cfg)
        steer, throttle, brake, info = ctrl.step(frame, now=time.monotonic())

        base, ext = os.path.splitext(out_path)
        if not ext:
            ext = ".jpg"
            out_path = base + ext
        debug_path = base + "_debug" + ext
        masks_path = base + "_masks" + ext

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, frame)
        cv2.imwrite(debug_path, ctrl.render_debug(info))
        cv2.imwrite(masks_path, render_masks_panel(info))

        print("[capture] Frame original :", out_path, frame.shape)
        print("[capture] Debug overlay  :", debug_path)
        print("[capture] Mascaras HSV   :", masks_path)
        print(
            "[capture] Controller -> state=%s valid=%s steer=%+.2f throttle=%.2f e_lat=%+.2f n_dets=%d cones=%d"
            % (
                info.get("cone_state"),
                info.get("valid"),
                steer,
                throttle,
                info.get("e_lat", 0.0),
                info.get("n_dets", 0),
                len(info.get("all_cones", [])),
            )
        )
    finally:
        cap.release()


def run_test_actuators(cfg_data, speed_override):
    limo_cfg = dict(cfg_data["limo"])
    if speed_override is not None:
        limo_cfg["max_speed_mps"] = min(float(speed_override), 0.40)

    print("[test-actuators] Conectando ao chassi LIMO em %s..." % limo_cfg["port"], flush=True)
    client, driver_cfg = make_limo_client(limo_cfg)
    try:
        # Aguarda telemetria inicial da STM32 (ate 2.5s)
        status = None
        for _ in range(15):
            status = client.request({"command": "status"})
            if status.get("rx_frames", 0) > 0:
                break
            time.sleep(0.15)

        print("[test-actuators] Status STM32:", json.dumps(status, indent=2), flush=True)
        if not status.get("ready"):
            print(
                "[test-actuators] ATENCAO: LIMO nao esta pronto (ready=False). "
                "Verifique: chave de modo Ackermann (motion_mode=1), modo comando (control_mode=1), "
                "emergencia solta (vehicle_state=0, error_code=0).",
                flush=True,
            )
            return

        max_st = driver_cfg["max_steering_rad"]
        sign = -1.0 if driver_cfg["invert_steering"] else 1.0
        test_speed = min(0.15, driver_cfg["max_speed_mps"])
        steps = [
            ("DIRECAO ESQUERDA (controller steer=-0.7)", 0.0, -0.7 * max_st * sign, 1.2),
            ("DIRECAO CENTRO   (controller steer= 0.0)", 0.0,  0.0,                0.8),
            ("DIRECAO DIREITA  (controller steer=+0.7)", 0.0, +0.7 * max_st * sign, 1.2),
            ("DIRECAO CENTRO   (controller steer= 0.0)", 0.0,  0.0,                0.6),
            ("MOTOR FRENTE LENTO (%.2f m/s)" % test_speed, test_speed, 0.0,        1.2),
            ("PARADA TOTAL",                             0.0,  0.0,                0.5),
        ]

        for label, spd, st_rad, dur in steps:
            print("[test-actuators] >>> %s | cmd=(spd=%.2f m/s, steer_uart=%+.3f rad)" % (label, spd, st_rad), flush=True)
            t0 = time.monotonic()
            last_rep = None
            while time.monotonic() - t0 < dur:
                last_rep = client.request({"command": "motion", "speed": spd, "steering": st_rad})
                time.sleep(0.1)
            if last_rep:
                print(
                    "                  feedback: v=%.2f m/s | inner_ang=%+.3f rad | bat=%.1fV"
                    % (
                        float(last_rep.get("linear_velocity_mps", 0.0)),
                        float(last_rep.get("steering_inner_angle_rad", 0.0)),
                        float(last_rep.get("battery_voltage", 0.0)),
                    ),
                    flush=True,
                )
    finally:
        try:
            client.command(0.0, 0.0)
        except Exception:
            pass
        client.close()
        print("[test-actuators] Finalizado e motores em neutro (0, 0).", flush=True)


def run_loop(cfg_data, drive_enabled, duration_s, max_speed_override, avoid_cones_override, debug_dir, save_every):
    cam_cfg = cfg_data["camera"]
    limo_cfg = dict(cfg_data["limo"])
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

    cap = open_camera(cam_cfg)
    client = None
    max_lost = int(limo_cfg.get("max_lost_frames", 12))

    try:
        if drive_enabled:
            client, driver_cfg = make_limo_client(limo_cfg)
            limo_cfg["max_speed_mps"] = driver_cfg["max_speed_mps"]
            limo_cfg["max_steering_rad"] = driver_cfg["max_steering_rad"]
            status = None
            for _ in range(15):
                status = client.request({"command": "status"})
                if status.get("ready"):
                    break
                time.sleep(0.15)
            if not status or not status.get("ready"):
                raise RuntimeError("LIMO nao pronto (ready=False): %s" % (status,))
            print(
                "[runner] MODO DRIVE ATIVO | porta=%s max_v=%.2f m/s invert_steer=%s cones=%s bat=%.1fV"
                % (
                    driver_cfg["port"],
                    driver_cfg["max_speed_mps"],
                    driver_cfg["invert_steering"],
                    ctrl_cfg.avoid_cones,
                    float(status.get("battery_voltage", 0.0)),
                ),
                flush=True,
            )
        else:
            print(
                "[runner] MODO DRY-RUN (motores DESLIGADOS) | camera=%s cones=%s"
                % (cam_cfg.get("device"), ctrl_cfg.avoid_cones),
                flush=True,
            )

        t_start = time.monotonic()
        last_log = t_start
        frames = 0
        cam_fail = 0
        lost_lane = 0

        while not stop_flag["stop"]:
            now = time.monotonic()
            if duration_s > 0 and (now - t_start) >= duration_s:
                print("[runner] Duracao alvo (%.1fs) atingida." % duration_s, flush=True)
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                cam_fail += 1
                if client is not None:
                    client.command(0.0, 0.0)
                if cam_fail >= 5:
                    print("[runner] ERRO: perda consecutiva de frames da camera -> parada!", flush=True)
                    break
                time.sleep(0.02)
                continue
            cam_fail = 0
            frames += 1

            frame = preprocess_frame(frame, cam_cfg)
            steer, throttle, brake, info = ctrl.step(frame, now=now)

            if info.get("valid"):
                lost_lane = 0
            else:
                lost_lane += 1

            if lost_lane >= max_lost:
                speed_mps, steer_rad = 0.0, 0.0
            else:
                speed_mps, steer_rad = map_control_to_limo(steer, throttle, brake, limo_cfg)

            if client is not None:
                client.command(speed_mps, steer_rad)

            if debug_dir and save_every > 0 and (frames % save_every == 0):
                out_jpg = os.path.join(debug_dir, "f%05d.jpg" % frames)
                cv2.imwrite(out_jpg, ctrl.render_debug(info))

            if now - last_log >= 1.0:
                fps = frames / max(1e-3, now - t_start)
                last_log = now
                print(
                    "[runner] t=%5.1fs fps=%4.1f state=%-12s valid=%s e_lat=%+.2f st=%+.2f -> v=%.2fm/s ang=%+.3frad dets=%2d cones=%d"
                    % (
                        now - t_start,
                        fps,
                        info.get("cone_state", "RIGHT"),
                        "OK" if info.get("valid") else "NO",
                        float(info.get("e_lat", 0.0)),
                        steer,
                        speed_mps,
                        steer_rad,
                        int(info.get("n_dets", 0)),
                        len(info.get("all_cones", [])),
                    ),
                    flush=True,
                )
    finally:
        if client is not None:
            for _ in range(3):
                try:
                    client.command(0.0, 0.0)
                except Exception:
                    pass
                time.sleep(0.05)
            try:
                client.close()
            except Exception:
                pass
            print("[runner] Parada de seguranca enviada ao LIMO (0, 0).", flush=True)
        cap.release()
        print("[runner] Camera liberada e encerrado.", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Runner ponte RightLaneController -> AgileX LIMO")
    ap.add_argument("--config", default=DEFAULT_CFG_PATH, help="JSON de calibracao")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Roda visao sem acionar motores (padrao)")
    mode.add_argument("--capture", metavar="PATH", help="Captura 1 frame + debug + mascaras HSV")
    mode.add_argument("--test-actuators", action="store_true", help="Teste curto de direcao/motor com rodas no ar")
    mode.add_argument("--drive", action="store_true", help="Aciona motores reais do LIMO")
    ap.add_argument("--duration", type=float, default=0.0, help="Duracao maxima em segundos (0 = ate Ctrl+C)")
    ap.add_argument("--max-speed", type=float, default=None, help="Sobrescreve velocidade maxima (m/s)")
    ap.add_argument("--no-cones", action="store_true", help="Desativa desvio de cones")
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
        )


if __name__ == "__main__":
    main()
