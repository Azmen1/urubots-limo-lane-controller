#!/usr/bin/env python3
"""Runner & avaliador para a pista com cones ('race'):
anda na faixa direita, desvia dos cones pela pista da esquerda e retorna para
a faixa direita logo apos passar do cone ("contornando" o cone).

Usa contagem de voltas por posicao (pos_x, pos_z) porque activeNode nao
incrementa na cena 'race' desta build do DonkeySim.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="race")
    ap.add_argument("--laps", type=int, default=2, help="Numero de voltas (0 = continuo)")
    ap.add_argument("--keep-running", action="store_true")
    ap.add_argument("--debug-dir", default="/home/pitter/Desktop/Jetson_Backup_20261215/debug_race_cones")
    ap.add_argument("--out", default="/home/pitter/Desktop/Jetson_Backup_20261215/race_cones_results.json")
    ap.add_argument("--server-url", default="http://127.0.0.1:5000")
    args = ap.parse_args()

    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)
        for f in os.listdir(args.debug_dir):
            if f.endswith(".jpg"):
                os.remove(os.path.join(args.debug_dir, f))

    cfg = RightLaneConfig(avoid_cones=True)
    ctrl = RightLaneController(cfg)

    sock = socket.create_connection(("127.0.0.1", 9091), timeout=5)
    sock.settimeout(2.0)
    buf = b""

    send(sock, {"msg_type": "exit_scene"})
    time.sleep(0.8)
    send(sock, {"msg_type": "load_scene", "scene_name": args.scene})

    t_start = None
    last_lap_t = None
    last_log = 0.0
    frames = 0
    laps = 0
    prev_state = "RIGHT"
    stuck_frames = 0

    spawn_xz = None
    prev_xz = None
    lap_dist = 0.0
    total_dist = 0.0

    overtakes = 0
    cur_overtakes = 0
    hits = []
    cur_hits = 0
    right_border_cross = 0
    cur_right_border_cross = 0
    left_outer_cross = 0
    cur_left_outer_cross = 0

    state_counts = {"RIGHT": 0, "SHIFT_LEFT": 0, "PASS_CONE": 0, "RETURN_RIGHT": 0}
    right_elats = []
    cur_right_elats = []
    all_speeds = []
    cur_speeds = []
    lap_stats = []
    saved_snaps = 0

    print(f"[race] Iniciando em '{args.scene}' com desvio de cones pela esquerda | meta={args.laps or 'continuo'} voltas", flush=True)

    try:
        while True:
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                if t_start is None:
                    send(sock, {"msg_type": "load_scene", "scene_name": args.scene})
                continue
            if not chunk:
                print("[race] Conexao encerrada.", flush=True)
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
                            "car_name": "Urubots Cones",
                            "font_size": "80",
                        })
                    send(sock, {"msg_type": "control", "steering": "0", "throttle": "0", "brake": "0"})
                elif kind == "telemetry":
                    now = time.monotonic()
                    px, pz = float(msg.get("pos_x", 0.0)), float(msg.get("pos_z", 0.0))
                    if t_start is None:
                        t_start = now
                        last_lap_t = now
                        last_log = now
                        spawn_xz = (px, pz)
                        prev_xz = spawn_xz
                        print(f"[race] Spawn em pos=({px:.2f}, {pz:.2f}) -> largada!", flush=True)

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
                    state = info.get("cone_state", "RIGHT")
                    e_lat = float(info.get("e_lat", 0.0))
                    in_left = bool(info.get("wrong_lane", False))

                    step_d = math.hypot(px - prev_xz[0], pz - prev_xz[1])
                    if step_d < 1.0:
                        lap_dist += step_d
                        total_dist += step_d
                    prev_xz = (px, pz)

                    state_counts[state] = state_counts.get(state, 0) + 1
                    all_speeds.append(spd)
                    cur_speeds.append(spd)
                    if state == "RIGHT" and not in_left:
                        right_elats.append(e_lat)
                        cur_right_elats.append(e_lat)

                    dets = info.get("detections", [])
                    near_r = [d.xr for d in dets if d.y >= 94 and d.has_raw_xr and d.xr is not None]
                    near_l = [d.xl for d in dets if d.y >= 94 and d.has_raw_xl and d.xl is not None]
                    if info.get("xr_is_solid") and not in_left and near_r and float(np.median(near_r)) <= cfg.car_x:
                        right_border_cross += 1
                        cur_right_border_cross += 1
                    if in_left and near_l and float(np.median(near_l)) >= cfg.car_x:
                        left_outer_cross += 1
                        cur_left_outer_cross += 1

                    if state != prev_state:
                        print(f"[race] t={now - t_start:5.1f}s f={frames:4d} v={laps+1} d={lap_dist:4.1f}m STATE: {prev_state} -> {state} (st={steer:+.2f})", flush=True)
                        if state == "SHIFT_LEFT":
                            overtakes += 1
                            cur_overtakes += 1
                        if args.debug_dir and saved_snaps < 24:
                            saved_snaps += 1
                            vis = ctrl.render_debug(info)
                            cv2.putText(vis, f"f={frames} v={laps+1} d={lap_dist:.1f}m {prev_state}->{state}", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1)
                            cv2.imwrite(os.path.join(args.debug_dir, f"tr_{saved_snaps:02d}_f{frames:04d}_{state}.jpg"), vis)
                        prev_state = state

                    if hit != "none":
                        hits.append({"frame": frames, "lap": laps + 1, "hit": hit, "state": state, "pos": [round(px, 2), round(pz, 2)]})
                        cur_hits += 1
                        print(f"[race] !!! HIT at f={frames} v={laps+1} d={lap_dist:.1f}m: {hit} (state={state})", flush=True)
                        if args.debug_dir and saved_snaps < 30:
                            saved_snaps += 1
                            vis = ctrl.render_debug(info)
                            cv2.putText(vis, f"HIT {hit} f={frames} v={laps+1}", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
                            cv2.imwrite(os.path.join(args.debug_dir, f"hit_{saved_snaps:02d}_f{frames:04d}.jpg"), vis)

                    if args.server_url and frames % 3 == 0:
                        vis = ctrl.render_debug(info)
                        cv2.putText(vis, f"Race V{laps+1} d={lap_dist:.1f}m desv={overtakes} hits={len(hits)}", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
                        ok_j, enc = cv2.imencode(".jpg", vis)
                        if ok_j:
                            post_frame(enc.tobytes(), args.server_url)

                    if frames > 60 and spd < 0.03:
                        stuck_frames += 1
                    else:
                        stuck_frames = 0
                    if not args.keep_running and stuck_frames >= 120:
                        print(f"[race] Travado no frame {frames} (v={laps+1}, d={lap_dist:.1f}m, state={state})", flush=True)
                        break

                    # Lap completion by returning near spawn after >12m traveled
                    dist_to_spawn = math.hypot(px - spawn_xz[0], pz - spawn_xz[1])
                    if lap_dist > 12.0 and dist_to_spawn < 0.85:
                        laps += 1
                        lap_dur = now - last_lap_t
                        last_lap_t = now
                        arr_l = np.abs(np.array(cur_right_elats)) if cur_right_elats else np.zeros(1)
                        arr_s = np.array(cur_speeds) if cur_speeds else np.zeros(1)
                        ls = {
                            "lap": laps,
                            "time_s": round(lap_dur, 2),
                            "distance_m": round(lap_dist, 2),
                            "overtakes": cur_overtakes,
                            "right_lane_mean_abs_elat": round(float(arr_l.mean()), 4),
                            "right_lane_pct_centered": round(100.0 * float(np.mean(arr_l <= 0.35)), 2),
                            "right_lane_pct_inside": round(100.0 * float(np.mean(arr_l <= 0.70)), 2),
                            "mean_speed": round(float(arr_s.mean()), 3),
                            "right_border_crossings": cur_right_border_cross,
                            "left_outer_crossings": cur_left_outer_cross,
                            "hits": cur_hits,
                        }
                        lap_stats.append(ls)
                        print(
                            f"[race] >>> VOLTA {laps:2d} CONCLUIDA em {lap_dur:5.2f}s ({lap_dist:.1f}m) | "
                            f"desvios={cur_overtakes} | dir(|e|={ls['right_lane_mean_abs_elat']:.3f}, "
                            f"centro={ls['right_lane_pct_centered']:5.1f}%, dentro={ls['right_lane_pct_inside']:5.1f}%) | "
                            f"borda(R/L)={cur_right_border_cross}/{cur_left_outer_cross} | hits={cur_hits}",
                            flush=True,
                        )
                        lap_dist = 0.0
                        cur_overtakes = 0
                        cur_hits = 0
                        cur_right_border_cross = 0
                        cur_left_outer_cross = 0
                        cur_right_elats = []
                        cur_speeds = []
                        if args.laps > 0 and laps >= args.laps:
                            break

                    if now - last_log >= 5.0:
                        last_log = now
                        print(
                            f"[race] t={now - t_start:5.1f}s f={frames:4d} v={laps+1} d={lap_dist:4.1f}m "
                            f"state={state:12s} spd={spd:.2f} e_lat={e_lat:+.2f} st={steer:+.2f} desv={overtakes} hits={len(hits)}",
                            flush=True,
                        )
            if (args.laps > 0 and laps >= args.laps) or (not args.keep_running and stuck_frames >= 120):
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

    arr_r = np.abs(np.array(right_elats)) if right_elats else np.zeros(1)
    summary = {
        "scene": args.scene,
        "laps_completed": laps,
        "total_time_s": round(time.monotonic() - t_start, 2) if t_start else 0.0,
        "total_distance_m": round(total_dist, 2),
        "total_frames": frames,
        "overtakes_initiated": overtakes,
        "state_counts": state_counts,
        "right_lane_mean_abs_elat": round(float(arr_r.mean()), 4),
        "right_lane_pct_centered": round(100.0 * float(np.mean(arr_r <= 0.35)), 2),
        "right_lane_pct_inside": round(100.0 * float(np.mean(arr_r <= 0.70)), 2),
        "right_border_crossings": right_border_cross,
        "left_outer_crossings": left_outer_cross,
        "mean_speed": round(float(np.mean(all_speeds)), 3) if all_speeds else 0.0,
        "hits_count": len(hits),
        "hits": hits[:20],
        "per_lap": lap_stats,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
    print("\n=== RESUMO RACE COM CONES ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
