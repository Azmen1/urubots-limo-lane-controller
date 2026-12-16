#!/usr/bin/env python3
"""Benchmark formal na pista externa continua (3 testes seguidos x 10 voltas = 30 voltas).

Posiciona o veiculo no anel externo continuo de 'urban_no_conos' (sem cones, sem faixas de pedestres)
e avalia RightLaneController (100% visao por camera) em 3 baterias independentes de 10 voltas.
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


def run_single_test(
    test_idx: int,
    scene: str,
    target_laps: int,
    max_duration_s: float,
    debug_dir: str,
    server_url: str,
):
    cfg = RightLaneConfig()
    ctrl = RightLaneController(cfg)

    sock = socket.create_connection(("127.0.0.1", 9091), timeout=5)
    sock.settimeout(2.0)
    buf = b""

    send(sock, {"msg_type": "exit_scene"})
    time.sleep(1.0)
    send(sock, {"msg_type": "load_scene", "scene_name": scene})

    teleported = False
    settle_frames = 0
    t_start = None
    last_lap_t = None
    frames = 0
    laps = 0
    stuck_frames = 0
    status = "completed"

    spawn_xz = None
    prev_xz = None
    lap_dist = 0.0
    total_dist = 0.0

    lap_times = []
    lap_stats = []
    cur_elats = []
    cur_speeds = []
    cur_rcross = cur_lcross = cur_wrong = cur_hits = 0

    all_elats = []
    all_speeds = []
    rcross = lcross = wrong_frames = 0
    hits = []
    saved_events = 0

    print(f"\n==================== TESTE EXTERNO {test_idx} ({target_laps} voltas) ====================", flush=True)

    try:
        while True:
            if t_start is not None and (time.monotonic() - t_start) >= max_duration_s:
                status = "timeout"
                print(f"[OT{test_idx}] Timeout ({max_duration_s:.0f}s) na volta {laps+1}.", flush=True)
                break
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                if not teleported:
                    send(sock, {"msg_type": "load_scene", "scene_name": scene})
                continue
            if not chunk:
                status = "disconnected"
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
                    send(sock, {"msg_type": "load_scene", "scene_name": scene})
                elif kind in ("need_car_config", "car_loaded"):
                    if kind == "need_car_config":
                        send(sock, {
                            "msg_type": "car_config",
                            "body_style": "donkey",
                            "body_r": "0",
                            "body_g": "180",
                            "body_b": "80",
                            "car_name": f"Outer T{test_idx}",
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
                    r_cross = bool(near_r and float(np.median(near_r)) <= cfg.car_x)
                    l_cross = bool(near_l and float(np.median(near_l)) >= cfg.car_x)

                    if r_cross:
                        rcross += 1
                        cur_rcross += 1
                    if l_cross:
                        lcross += 1
                        cur_lcross += 1
                    if wrong:
                        wrong_frames += 1
                        cur_wrong += 1
                    if hit != "none":
                        hits.append({"frame": frames, "lap": laps + 1, "hit": hit, "pos": [round(px, 2), round(pz, 2)]})
                        cur_hits += 1

                    if debug_dir and saved_events < 6 and (hit != "none" or r_cross or l_cross or wrong) and frames % 15 == 0:
                        saved_events += 1
                        vis = ctrl.render_debug(info)
                        tag = "hit" if hit != "none" else ("rcross" if r_cross else ("lcross" if l_cross else "wrong"))
                        cv2.putText(vis, f"OT{test_idx} L{laps+1} f={frames} {tag}", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                        cv2.imwrite(os.path.join(debug_dir, f"OT{test_idx}_{tag}_L{laps+1}_f{frames:05d}.jpg"), vis)

                    if server_url and frames % 4 == 0:
                        vis = ctrl.render_debug(info)
                        cv2.putText(vis, f"OT{test_idx} Volta {laps+1}/{target_laps} dist={lap_dist:.1f}m", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                        ok_j, enc = cv2.imencode(".jpg", vis)
                        if ok_j:
                            post_frame(enc.tobytes(), server_url)

                    if frames > 60 and spd < 0.03:
                        stuck_frames += 1
                    else:
                        stuck_frames = 0
                    if stuck_frames >= 150:
                        status = "stuck"
                        print(f"[OT{test_idx}] Travado no frame {frames} (volta {laps+1}, pos=({px:.2f},{pz:.2f})).", flush=True)
                        break

                    dist_to_spawn = math.hypot(px - spawn_xz[0], pz - spawn_xz[1])
                    if lap_dist > 12.0 and dist_to_spawn < 0.75:
                        laps += 1
                        lap_dur = now - last_lap_t
                        last_lap_t = now
                        lap_times.append(round(lap_dur, 2))
                        arr_l = np.abs(np.array(cur_elats))
                        arr_s = np.array(cur_speeds)
                        ls = {
                            "lap": laps,
                            "time_s": round(lap_dur, 2),
                            "distance_m": round(lap_dist, 2),
                            "frames": len(cur_elats),
                            "mean_abs_elat": round(float(arr_l.mean()), 4),
                            "p95_abs_elat": round(float(np.percentile(arr_l, 95)), 4),
                            "max_abs_elat": round(float(arr_l.max()), 4),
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
                            f"[OT{test_idx}] Volta {laps:2d}/{target_laps} em {lap_dur:5.2f}s ({lap_dist:.1f}m) | "
                            f"|e_lat| med={ls['mean_abs_elat']:.3f} p95={ls['p95_abs_elat']:.3f} max={ls['max_abs_elat']:.3f} | "
                            f"centro={ls['pct_centered_035']:5.1f}% dentro={ls['pct_inside_070']:5.1f}% | "
                            f"cruz(R/L)={cur_rcross}/{cur_lcross} wrong={cur_wrong} hits={cur_hits}",
                            flush=True,
                        )
                        lap_dist = 0.0
                        cur_elats = []
                        cur_speeds = []
                        cur_rcross = cur_lcross = cur_wrong = cur_hits = 0
                        if laps >= target_laps:
                            break
            if laps >= target_laps or status != "completed":
                break
    finally:
        try:
            send(sock, {"msg_type": "control", "steering": "0", "throttle": "0", "brake": "1"})
            send(sock, {"msg_type": "exit_scene"})
            time.sleep(0.5)
        except Exception:
            pass
        sock.close()

    total_time = round(time.monotonic() - t_start, 2) if t_start else 0.0
    arr_lat = np.array(all_elats) if all_elats else np.zeros(1)
    arr_abs = np.abs(arr_lat)
    arr_spd = np.array(all_speeds) if all_speeds else np.zeros(1)

    summary = {
        "test": test_idx,
        "scene": scene,
        "mode": "outer_continuous_loop",
        "status": status,
        "laps_completed": laps,
        "target_laps": target_laps,
        "total_time_s": total_time,
        "total_distance_m": round(total_dist, 2),
        "total_frames": frames,
        "lap_times_s": lap_times,
        "mean_lap_time_s": round(float(np.mean(lap_times)), 2) if lap_times else None,
        "std_lap_time_s": round(float(np.std(lap_times)), 2) if lap_times else None,
        "mean_speed": round(float(arr_spd.mean()), 3),
        "max_speed": round(float(arr_spd.max()), 3),
        "mean_abs_elat": round(float(arr_abs.mean()), 4),
        "median_abs_elat": round(float(np.median(arr_abs)), 4),
        "p95_abs_elat": round(float(np.percentile(arr_abs, 95)), 4),
        "p99_abs_elat": round(float(np.percentile(arr_abs, 99)), 4),
        "max_abs_elat": round(float(arr_abs.max()), 4),
        "pct_centered_035": round(100.0 * float(np.mean(arr_abs <= 0.35)), 2),
        "pct_inside_070": round(100.0 * float(np.mean(arr_abs <= 0.70)), 2),
        "pct_over_right_edge": round(100.0 * float(np.mean(arr_lat < -0.70)), 2),
        "pct_over_left_centerline": round(100.0 * float(np.mean(arr_lat > 0.70)), 2),
        "right_line_crossings": rcross,
        "left_line_crossings": lcross,
        "wrong_lane_frames": wrong_frames,
        "hits_count": len(hits),
        "hits": hits[:20],
        "per_lap": lap_stats,
    }
    print(
        f"[OT{test_idx}] RESUMO: status={status} voltas={laps}/{target_laps} tempo={total_time:.1f}s "
        f"med_volta={summary['mean_lap_time_s']}s |e_lat|={summary['mean_abs_elat']:.3f} "
        f"centro={summary['pct_centered_035']:.1f}% dentro={summary['pct_inside_070']:.1f}% "
        f"cruz(R/L)={rcross}/{lcross} wrong={wrong_frames} hits={len(hits)}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", type=int, default=3)
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--scene", default="urban_no_conos")
    ap.add_argument("--out", default="/home/pitter/Desktop/Jetson_Backup_20261215/benchmark_outer_3x10_results.json")
    ap.add_argument("--debug-dir", default="/home/pitter/Desktop/Jetson_Backup_20261215/debug_benchmark_outer_3x10")
    ap.add_argument("--server-url", default="http://127.0.0.1:5000")
    args = ap.parse_args()

    os.makedirs(args.debug_dir, exist_ok=True)
    for f in os.listdir(args.debug_dir):
        if f.endswith(".jpg"):
            os.remove(os.path.join(args.debug_dir, f))

    results = {
        "scene": args.scene,
        "mode": "outer_continuous_loop",
        "tests_planned": args.tests,
        "laps_per_test": args.laps,
        "tests": [],
    }
    for i in range(1, args.tests + 1):
        res = run_single_test(
            test_idx=i,
            scene=args.scene,
            target_laps=args.laps,
            max_duration_s=1000.0,
            debug_dir=args.debug_dir,
            server_url=args.server_url,
        )
        results["tests"].append(res)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        time.sleep(1.5)

    print("\n==================== BENCHMARK EXTERNO 3x10 FINALIZADO ====================", flush=True)
    print(f"Resultados salvos em: {args.out}", flush=True)


if __name__ == "__main__":
    main()
