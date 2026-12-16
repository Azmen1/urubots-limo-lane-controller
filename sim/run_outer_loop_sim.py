#!/usr/bin/env python3
"""Runner dedicado para a pista externa continua (sem cones, sem faixa de pedestres)
no DonkeySim (cena urban_no_conos posicionada no anel externo continuo).

Usa exclusivamente RightLaneController (100% visao por camera).
"""
import argparse
import base64
import json
import math
import os
import re
import socket
import time
import urllib.request

import cv2
import numpy as np

from right_lane_controller import RightLaneConfig, RightLaneController

# Posicao inicial no anel externo continuo de urban_no_conos (mesma pista da 'race', sem cones)
# Nota: esta build Unity aplica fator de escala 1/8 no comando set_position -> (-18.4, 1.4, 33.3) => (-2.30, 0.17, 4.16).
OUTER_SPAWN_CMD = {
    "pos_x": -18.4,
    "pos_y": 1.4,
    "pos_z": 33.3,
    "yaw_deg": 90.0,
}


def decode_json(line: bytes):
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        parts = re.split(r'("(?:\\.|[^"\\])*")', line.decode("utf-8", errors="replace"))
        for i in range(0, len(parts), 2):
            parts[i] = re.sub(r"(:\s*-?\d+),(\d+(?:[eE][+-]?\d+)?)(?=\s*[,}])", r"\1.\2", parts[i])
        return json.loads("".join(parts))


def send(sock: socket.socket, msg: dict):
    sock.sendall(json.dumps(msg).encode("utf-8"))


def post_frame(jpg_bytes: bytes, server_url: str):
    if not server_url:
        return
    try:
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}/api/sim/frame",
            data=jpg_bytes,
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=0.03):
            pass
    except Exception:
        pass


def teleport_to_outer_loop(sock: socket.socket):
    qy = math.sin(math.radians(OUTER_SPAWN_CMD["yaw_deg"]) / 2.0)
    qw = math.cos(math.radians(OUTER_SPAWN_CMD["yaw_deg"]) / 2.0)
    send(sock, {
        "msg_type": "set_position",
        "pos_x": f"{OUTER_SPAWN_CMD['pos_x']:.3f}",
        "pos_y": f"{OUTER_SPAWN_CMD['pos_y']:.3f}",
        "pos_z": f"{OUTER_SPAWN_CMD['pos_z']:.3f}",
        "Qx": "0.0",
        "Qy": f"{qy:.6f}",
        "Qz": "0.0",
        "Qw": f"{qw:.6f}",
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="urban_no_conos")
    ap.add_argument("--laps", type=int, default=3, help="Numero de voltas (0 = rodar continuamente)")
    ap.add_argument("--keep-running", action="store_true", help="Nao sair da cena ao terminar")
    ap.add_argument("--server-url", default="http://127.0.0.1:5000")
    ap.add_argument("--out", default="/home/pitter/Desktop/Jetson_Backup_20261215/outer_loop_results.json")
    args = ap.parse_args()

    cfg = RightLaneConfig()
    ctrl = RightLaneController(cfg)

    sock = socket.create_connection(("127.0.0.1", 9091), timeout=5)
    sock.settimeout(2.0)
    buf = b""

    send(sock, {"msg_type": "exit_scene"})
    time.sleep(0.8)
    send(sock, {"msg_type": "load_scene", "scene_name": args.scene})

    teleported = False
    settle_frames = 0
    t_start = None
    last_lap_t = None
    last_log = 0.0
    frames = 0
    laps = 0

    spawn_xz = None
    prev_xz = None
    lap_dist = 0.0
    total_dist = 0.0

    all_elats = []
    all_speeds = []
    cur_elats = []
    cur_speeds = []
    rcross = lcross = wrong_frames = 0
    cur_rcross = cur_lcross = cur_wrong = cur_hits = 0
    hits = []
    lap_stats = []
    stuck_frames = 0

    print(f"[outer] Iniciando na pista externa continua ('{args.scene}') | meta={args.laps if args.laps else 'continuo'} voltas", flush=True)

    try:
        while True:
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                if not teleported:
                    send(sock, {"msg_type": "load_scene", "scene_name": args.scene})
                continue
            if not chunk:
                print("[outer] Conexao encerrada.", flush=True)
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    msg = decode_json(line)
                except Exception:
                    continue
                kind = msg.get("msg_type")
                if kind == "scene_selection_ready":
                    send(sock, {"msg_type": "load_scene", "scene_name": args.scene})
                elif kind in ("need_car_config", "car_loaded"):
                    if kind == "need_car_config":
                        send(sock, {
                            "msg_type": "car_config",
                            "body_style": "donkey",
                            "body_r": "0",
                            "body_g": "180",
                            "body_b": "80",
                            "car_name": "Urubots Outer",
                            "font_size": "80",
                        })
                    send(sock, {"msg_type": "control", "steering": "0", "throttle": "0", "brake": "1"})
                elif kind == "telemetry":
                    now = time.monotonic()
                    if not teleported:
                        teleport_to_outer_loop(sock)
                        teleported = True
                        settle_frames = 8
                        ctrl.reset()
                        send(sock, {"msg_type": "control", "steering": "0", "throttle": "0", "brake": "1"})
                        continue
                    if settle_frames > 0:
                        settle_frames -= 1
                        send(sock, {"msg_type": "control", "steering": "0", "throttle": "0", "brake": "1"})
                        if settle_frames == 0:
                            spawn_xz = (float(msg["pos_x"]), float(msg["pos_z"]))
                            prev_xz = spawn_xz
                            t_start = now
                            last_lap_t = now
                            last_log = now
                            print(f"[outer] Posicionado em pos=({spawn_xz[0]:.2f}, {spawn_xz[1]:.2f}) yaw={msg['yaw']:.1f} -> largada!", flush=True)
                        continue

                    jpg = base64.b64decode(msg["image"])
                    bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue

                    steer, throttle, brake, info = ctrl.step(bgr, now=now)
                    send(sock, {
                        "msg_type": "control",
                        "steering": f"{steer:.4f}",
                        "throttle": f"{throttle:.4f}",
                        "brake": f"{brake:.4f}",
                    })

                    frames += 1
                    spd = float(msg.get("speed", 0.0))
                    hit = str(msg.get("hit", "none"))
                    e_lat = float(info.get("e_lat", 0.0))
                    wrong = bool(info.get("wrong_lane", False))

                    px, pz = float(msg["pos_x"]), float(msg["pos_z"])
                    step_d = math.hypot(px - prev_xz[0], pz - prev_xz[1])
                    if step_d < 1.0:
                        lap_dist += step_d
                        total_dist += step_d
                    prev_xz = (px, pz)

                    all_elats.append(e_lat)
                    all_speeds.append(spd)
                    cur_elats.append(e_lat)
                    cur_speeds.append(spd)

                    dets = info.get("detections", [])
                    near_r = [d.xr for d in dets if d.y >= 94 and d.has_raw_xr and d.xr is not None]
                    near_l = [d.xl for d in dets if d.y >= 94 and d.has_raw_xl and d.xl is not None]
                    if near_r and float(np.median(near_r)) <= cfg.car_x:
                        rcross += 1
                        cur_rcross += 1
                    if near_l and float(np.median(near_l)) >= cfg.car_x:
                        lcross += 1
                        cur_lcross += 1
                    if wrong:
                        wrong_frames += 1
                        cur_wrong += 1
                    if hit != "none":
                        hits.append({"frame": frames, "lap": laps + 1, "hit": hit, "pos": [round(px, 2), round(pz, 2)]})
                        cur_hits += 1

                    if args.server_url and frames % 3 == 0:
                        vis = ctrl.render_debug(info)
                        cv2.putText(vis, f"Externa Volta {laps+1} dist={lap_dist:.1f}m spd={spd:.2f}", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                        ok_j, enc = cv2.imencode(".jpg", vis)
                        if ok_j:
                            post_frame(enc.tobytes(), args.server_url)

                    # Lap completion when returning near spawn after >12m traveled
                    dist_to_spawn = math.hypot(px - spawn_xz[0], pz - spawn_xz[1])
                    if lap_dist > 12.0 and dist_to_spawn < 0.75:
                        laps += 1
                        lap_dur = now - last_lap_t
                        last_lap_t = now
                        arr_l = np.abs(np.array(cur_elats))
                        arr_s = np.array(cur_speeds)
                        ls = {
                            "lap": laps,
                            "time_s": round(lap_dur, 2),
                            "distance_m": round(lap_dist, 2),
                            "frames": len(cur_elats),
                            "mean_abs_elat": round(float(arr_l.mean()), 4),
                            "p95_abs_elat": round(float(np.percentile(arr_l, 95)), 4),
                            "pct_centered_035": round(100.0 * float(np.mean(arr_l <= 0.35)), 2),
                            "pct_inside_070": round(100.0 * float(np.mean(arr_l <= 0.70)), 2),
                            "mean_speed": round(float(arr_s.mean()), 3),
                            "right_line_crossings": cur_rcross,
                            "left_line_crossings": cur_lcross,
                            "wrong_lane_frames": cur_wrong,
                            "hits": cur_hits,
                        }
                        lap_stats.append(ls)
                        print(
                            f"[outer] Volta {laps:2d} concluida em {lap_dur:5.2f}s ({lap_dist:.1f}m) | "
                            f"|e_lat| med={ls['mean_abs_elat']:.3f} p95={ls['p95_abs_elat']:.3f} | "
                            f"centro={ls['pct_centered_035']:5.1f}% dentro={ls['pct_inside_070']:5.1f}% | "
                            f"cruz(R/L)={cur_rcross}/{cur_lcross} wrong={cur_wrong} hits={cur_hits}",
                            flush=True,
                        )
                        lap_dist = 0.0
                        cur_elats = []
                        cur_speeds = []
                        cur_rcross = cur_lcross = cur_wrong = cur_hits = 0
                        if args.laps > 0 and laps >= args.laps:
                            break

                    if frames > 60 and spd < 0.03:
                        stuck_frames += 1
                    else:
                        stuck_frames = 0
                    if not args.keep_running and stuck_frames >= 150:
                        print(f"[outer] Travado no frame {frames} pos=({px:.2f},{pz:.2f})", flush=True)
                        break

                    if now - last_log >= 5.0:
                        last_log = now
                        print(
                            f"[outer] t={now - t_start:5.1f}s f={frames:5d} volta={laps+1} dist={lap_dist:4.1f}m "
                            f"spd={spd:.2f} e_lat={e_lat:+.2f} st={steer:+.2f} dets={info.get('n_dets',0)}/{info.get('n_both',0)} "
                            f"cruz(R/L)={rcross}/{lcross} hits={len(hits)}",
                            flush=True,
                        )
            if (args.laps > 0 and laps >= args.laps) or (not args.keep_running and stuck_frames >= 150):
                break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            send(sock, {"msg_type": "control", "steering": "0", "throttle": "0", "brake": "1"})
            if not args.keep_running:
                send(sock, {"msg_type": "exit_scene"})
                time.sleep(0.4)
        except Exception:
            pass
        sock.close()

    if all_elats:
        arr_abs = np.abs(np.array(all_elats))
        arr_spd = np.array(all_speeds)
        summary = {
            "scene": args.scene,
            "mode": "outer_continuous_loop",
            "laps_completed": laps,
            "total_time_s": round(time.monotonic() - t_start, 2) if t_start else 0.0,
            "total_distance_m": round(total_dist, 2),
            "total_frames": frames,
            "mean_speed": round(float(arr_spd.mean()), 3),
            "mean_abs_elat": round(float(arr_abs.mean()), 4),
            "median_abs_elat": round(float(np.median(arr_abs)), 4),
            "p95_abs_elat": round(float(np.percentile(arr_abs, 95)), 4),
            "pct_centered_035": round(100.0 * float(np.mean(arr_abs <= 0.35)), 2),
            "pct_inside_070": round(100.0 * float(np.mean(arr_abs <= 0.70)), 2),
            "right_line_crossings": rcross,
            "left_line_crossings": lcross,
            "wrong_lane_frames": wrong_frames,
            "hits_count": len(hits),
            "hits": hits[:10],
            "per_lap": lap_stats,
        }
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2, ensure_ascii=False)
        print("\n=== RESUMO PISTA EXTERNA CONTINUA ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "per_lap"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
