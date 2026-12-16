#!/usr/bin/env python3
"""Benchmark automatizado: 3 testes seguidos x 10 voltas cada em urban_no_conos.

Coleta metricas por volta e por teste:
  - tempo por volta e tempo total
  - velocidade media / maxima
  - |e_lat| medio, mediana, p95, p99 e maximo
  - % centralizado (|e_lat| <= 0.35) e % dentro da faixa direita (|e_lat| <= 0.70)
  - cruzamentos reais de linha na regiao proxima ao parachoque (y >= 94):
      * right_line_crossings (xr <= car_x)
      * left_line_crossings (xl >= car_x)
  - frames em faixa errada (polaridade continua a esquerda / tracejada a direita)
  - colisoes (hit != "none")
  - screenshots de diagnostico de quaisquer eventos criticos
"""
import argparse
import base64
import json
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

    t_start = None
    last_lap_t = None
    frames = 0
    laps = 0
    prev_node = 0
    total_nodes = 0
    max_node_reached = 0
    stuck_frames = 0
    status = "completed"

    lap_times = []
    lap_stats = []
    cur_lap_elats = []
    cur_lap_speeds = []
    cur_lap_rcross = 0
    cur_lap_lcross = 0
    cur_lap_wrong = 0
    cur_lap_hits = 0

    all_elats = []
    all_speeds = []
    right_line_crossings = 0
    left_line_crossings = 0
    wrong_lane_frames = 0
    hits = []
    saved_events = 0

    print(f"\n==================== TESTE {test_idx} ({target_laps} voltas em '{scene}') ====================", flush=True)

    try:
        while True:
            if t_start is not None and (time.monotonic() - t_start) >= max_duration_s:
                status = "timeout"
                print(f"[T{test_idx}] Timeout atingido ({max_duration_s:.0f}s) na volta {laps+1}.", flush=True)
                break
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                if t_start is None:
                    send(sock, {"msg_type": "load_scene", "scene_name": scene})
                continue
            if not chunk:
                status = "disconnected"
                print(f"[T{test_idx}] Conexao encerrada pelo simulador.", flush=True)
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
                            "car_name": f"RightLane T{test_idx}",
                            "font_size": "80",
                        })
                    send(sock, {"msg_type": "control", "steering": "0", "throttle": "0", "brake": "0"})
                elif kind == "telemetry":
                    now = time.monotonic()
                    if t_start is None:
                        t_start = now
                        last_lap_t = now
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
                    cte = float(msg.get("cte", 0.0))
                    node = int(msg.get("activeNode", 0))
                    total_nodes = int(msg.get("totalNodes", total_nodes))
                    hit = str(msg.get("hit", "none"))
                    e_lat = float(info.get("e_lat", 0.0))
                    wrong_lane = bool(info.get("wrong_lane", False))

                    all_elats.append(e_lat)
                    all_speeds.append(spd)
                    cur_lap_elats.append(e_lat)
                    cur_lap_speeds.append(spd)

                    # Strict near-bumper pixel crossing checks (y >= 94)
                    dets = info.get("detections", [])
                    near_r = [d.xr for d in dets if d.y >= 94 and d.has_raw_xr and d.xr is not None]
                    near_l = [d.xl for d in dets if d.y >= 94 and d.has_raw_xl and d.xl is not None]
                    r_cross = bool(near_r and float(np.median(near_r)) <= cfg.car_x)
                    l_cross = bool(near_l and float(np.median(near_l)) >= cfg.car_x)

                    if r_cross:
                        right_line_crossings += 1
                        cur_lap_rcross += 1
                    if l_cross:
                        left_line_crossings += 1
                        cur_lap_lcross += 1
                    if wrong_lane:
                        wrong_lane_frames += 1
                        cur_lap_wrong += 1

                    if hit != "none":
                        hits.append({"frame": frames, "lap": laps + 1, "node": node, "hit": hit, "cte": round(cte, 3)})
                        cur_lap_hits += 1

                    # Save occasional diagnostic image on actual crossing or hit
                    if debug_dir and saved_events < 6 and (hit != "none" or r_cross or l_cross or wrong_lane) and frames % 20 == 0:
                        saved_events += 1
                        vis = ctrl.render_debug(info)
                        tag = "hit" if hit != "none" else ("rcross" if r_cross else ("lcross" if l_cross else "wrong"))
                        cv2.putText(vis, f"T{test_idx} L{laps+1} f={frames} n={node} {tag}", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                        cv2.imwrite(os.path.join(debug_dir, f"T{test_idx}_{tag}_L{laps+1}_f{frames:05d}.jpg"), vis)

                    if server_url and frames % 4 == 0:
                        vis = ctrl.render_debug(info)
                        cv2.putText(vis, f"T{test_idx} Volta {laps+1}/{target_laps} n={node}/{total_nodes}", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                        ok_j, enc = cv2.imencode(".jpg", vis)
                        if ok_j:
                            post_frame(enc.tobytes(), server_url)

                    if node > max_node_reached:
                        max_node_reached = node

                    if frames > 60 and spd < 0.03:
                        stuck_frames += 1
                    else:
                        stuck_frames = 0
                    if stuck_frames >= 150:
                        status = "stuck"
                        print(f"[T{test_idx}] Carro travado no frame {frames} (volta {laps+1}, node={node}).", flush=True)
                        break

                    # Detect lap completion (wrap from near total_nodes back to 0..5)
                    if total_nodes > 20 and prev_node >= total_nodes - 6 and node <= 5:
                        laps += 1
                        lap_dur = now - last_lap_t
                        last_lap_t = now
                        lap_times.append(round(lap_dur, 2))
                        arr_l = np.abs(np.array(cur_lap_elats))
                        arr_s = np.array(cur_lap_speeds)
                        ls = {
                            "lap": laps,
                            "time_s": round(lap_dur, 2),
                            "frames": len(cur_lap_elats),
                            "mean_abs_elat": round(float(arr_l.mean()), 4),
                            "p95_abs_elat": round(float(np.percentile(arr_l, 95)), 4),
                            "max_abs_elat": round(float(arr_l.max()), 4),
                            "pct_centered_035": round(100.0 * float(np.mean(arr_l <= 0.35)), 2),
                            "pct_inside_070": round(100.0 * float(np.mean(arr_l <= 0.70)), 2),
                            "mean_speed": round(float(arr_s.mean()), 3),
                            "right_line_crossings": cur_lap_rcross,
                            "left_line_crossings": cur_lap_lcross,
                            "wrong_lane_frames": cur_lap_wrong,
                            "hits": cur_lap_hits,
                        }
                        lap_stats.append(ls)
                        print(
                            f"[T{test_idx}] Volta {laps:2d}/{target_laps} concluida em {lap_dur:5.2f}s | "
                            f"|e_lat| med={ls['mean_abs_elat']:.3f} p95={ls['p95_abs_elat']:.3f} | "
                            f"centro={ls['pct_centered_035']:5.1f}% dentro={ls['pct_inside_070']:5.1f}% | "
                            f"cruz(R/L)={cur_lap_rcross}/{cur_lap_lcross} wrong={cur_lap_wrong} hits={cur_lap_hits}",
                            flush=True,
                        )
                        cur_lap_elats = []
                        cur_lap_speeds = []
                        cur_lap_rcross = 0
                        cur_lap_lcross = 0
                        cur_lap_wrong = 0
                        cur_lap_hits = 0
                        if laps >= target_laps:
                            break
                    prev_node = node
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
        "status": status,
        "laps_completed": laps,
        "target_laps": target_laps,
        "total_time_s": total_time,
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
        "right_line_crossings": right_line_crossings,
        "left_line_crossings": left_line_crossings,
        "wrong_lane_frames": wrong_lane_frames,
        "hits_count": len(hits),
        "hits": hits[:20],
        "per_lap": lap_stats,
    }
    print(
        f"[T{test_idx}] RESUMO: status={status} voltas={laps}/{target_laps} tempo={total_time:.1f}s "
        f"med_volta={summary['mean_lap_time_s']}s |e_lat|={summary['mean_abs_elat']:.3f} "
        f"centro={summary['pct_centered_035']:.1f}% dentro={summary['pct_inside_070']:.1f}% "
        f"cruz(R/L)={right_line_crossings}/{left_line_crossings} wrong={wrong_lane_frames} hits={len(hits)}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", type=int, default=3)
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--scene", default="urban_no_conos")
    ap.add_argument("--out", default="/home/pitter/Desktop/Jetson_Backup_20261215/benchmark_3x10_results.json")
    ap.add_argument("--debug-dir", default="/home/pitter/Desktop/Jetson_Backup_20261215/debug_benchmark_3x10")
    ap.add_argument("--server-url", default="http://127.0.0.1:5000")
    args = ap.parse_args()

    os.makedirs(args.debug_dir, exist_ok=True)
    for f in os.listdir(args.debug_dir):
        if f.endswith(".jpg"):
            os.remove(os.path.join(args.debug_dir, f))

    results = {"scene": args.scene, "tests_planned": args.tests, "laps_per_test": args.laps, "tests": []}
    for i in range(1, args.tests + 1):
        res = run_single_test(
            test_idx=i,
            scene=args.scene,
            target_laps=args.laps,
            max_duration_s=1500.0,
            debug_dir=args.debug_dir,
            server_url=args.server_url,
        )
        results["tests"].append(res)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        time.sleep(1.5)

    print("\n==================== BENCHMARK 3x10 FINALIZADO ====================", flush=True)
    print(f"Resultados salvos em: {args.out}", flush=True)


if __name__ == "__main__":
    main()
