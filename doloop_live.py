#!/usr/bin/env python3
"""Doloop live optical anomaly monitor — low-cost prototype, NOT a safety/quality-certified system.

Full-frame local-contrast analysis, no manually provided defect coordinates or external AI APIs.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Continuous vision monitoring: alarm + defect recordings")
    p.add_argument("--source", default="0", help="Camera number (0,1...), video path, or IP-camera stream URL")
    p.add_argument("--mode", default="auto", choices=["auto", "backlight", "darkfield"], help="Lighting mode")
    p.add_argument("--sensitivity", type=int, default=3, choices=range(1, 6), metavar="1..5")
    p.add_argument("--min-area", type=int, default=25, help="Minimum connected blob area in processed pixels")
    p.add_argument("--max-width", type=int, default=1000, help="Scale down frames for CPU processing; 0 = native")
    p.add_argument("--fps", type=float, default=0, help="Recording FPS; 0 uses camera/video metadata or 20")
    p.add_argument("--pre", type=float, default=3, help="Seconds to save before alarm")
    p.add_argument("--post", type=float, default=5, help="Seconds to save after alarm")
    p.add_argument("--output", default="captures", help="Folder for recorded events")
    p.add_argument("--no-gui", action="store_true", help="Run without OpenCV desktop window")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (for smoke tests)")
    return p.parse_args()


def local_anomaly_detector(frame: np.ndarray, mode: str, sensitivity: int, min_area: int):
    """Returns (boxes, mask, resolved_mode). Boxes are computed over FULL frame, automatically.

    A model-free candidate detector: uneven illumination compensation + local dark/light
    anomalies + elongated edge structures. It may mistake glare, fingerprints or wrinkles
    for manufacturing defects. Must be validated against labeled line footage.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    bg_k = max(31, int(min(h, w) * 0.08) | 1)
    background = cv2.GaussianBlur(smooth, (bg_k, bg_k), 0)
    resolved_mode = ("backlight" if np.median(gray) > 105 else "darkfield") if mode == "auto" else mode
    dark = cv2.subtract(background, smooth)
    bright = cv2.subtract(smooth, background)
    # Thresholds in gray levels; sensitivity 1 conservative -> 5 more sensitive.
    threshold = {1: 25, 2: 20, 3: 16, 4: 12, 5: 9}[sensitivity]
    if resolved_mode == "darkfield":
        _, mask = cv2.threshold(bright, threshold, 255, cv2.THRESH_BINARY)
    else:
        _, dark_mask = cv2.threshold(dark, threshold, 255, cv2.THRESH_BINARY)
        _, bright_mask = cv2.threshold(bright, threshold + 7, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_or(dark_mask, bright_mask)
    # Remove isolated sensor/monitor pixel artifacts.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # Exclude image edges, where the physical film and lightbox ends tend to be visible.
    # No operator-selected ROI; same proportional border for every frame.
    padx, pady = max(8, int(w * .04)), max(8, int(h * .04))
    mask[:pady] = 0
    mask[h-pady:] = 0
    mask[:, :padx] = 0
    mask[:, w-padx:] = 0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    candidates = []
    for i in range(1, n):
        x, y, bw, bh, area = map(int, stats[i])
        if area < min_area:
            continue
        if bw > .7*w or bh > .7*h:
            continue
        # Reject extensive low-contrast screen banding while preserving compact spots
        # and scratches in addition to the usual connected regions.
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 25 and area < 2 * min_area:
            continue
        contrast = max(float(dark[y:y+bh, x:x+bw].max()), float(bright[y:y+bh, x:x+bw].max()))
        candidates.append({"box": [x, y, bw, bh], "area": area, "contrast": round(contrast, 1),
                           "type": "line-like" if aspect > 4 else "spot/shape"})
    # Nearby fragments often belong to the same visible defect: merge these for
    # clearer operator alerts instead of drawing 15 overlapping boxes on one stain.
    gap = max(5, int(min(h, w) * .025))
    groups = []
    for c in candidates:
        x, y, bw, bh = c["box"]
        adjacent = []
        for j, other in enumerate(groups):
            xx, yy, ww, hh = other["box"]
            if x <= xx + ww + gap and xx <= x + bw + gap and y <= yy + hh + gap and yy <= y + bh + gap:
                adjacent.append(j)
        for j in reversed(adjacent):
            other = groups.pop(j)
            xx, yy, ww, hh = other["box"]
            x1, y1 = min(x, xx), min(y, yy)
            x2, y2 = max(x+bw, xx+ww), max(y+bh, yy+hh)
            x, y, bw, bh = x1, y1, x2-x1, y2-y1
            c["area"] += other["area"]
            c["contrast"] = max(c["contrast"], other["contrast"])
            c["box"] = [x, y, bw, bh]
        ratio = max(bw, bh) / max(1, min(bw, bh))
        c["type"] = "line-like" if ratio > 4 else "spot/shape"
        groups.append(c)
    groups.sort(key=lambda c: c["area"] * c["contrast"], reverse=True)
    return groups[:30], mask, resolved_mode


def annotate(frame, detections, fps, mode, sensitivity, confirmed=False, recording=False):
    out = frame.copy()
    h, w = out.shape[:2]
    for d in detections:
        x, y, bw, bh = d["box"]
        col = (0, 185, 255) if d["type"] == "line-like" else (0, 80, 255)
        cv2.rectangle(out, (x, y), (x+bw, y+bh), col, 2)
        title = f'{d["type"]} {d["contrast"]:.0f}'
        cv2.putText(out, title, (x, max(20, y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
    bg = out[:40, :].copy()
    cv2.rectangle(out, (0, 0), (w, 42), (18, 25, 32), -1)
    status = "ALERT" if confirmed else "CANDIDATES" if detections else "MONITORING"
    cv2.putText(out, f"DOLOOP LIVE | {status} | {mode} | sens {sensitivity} | {fps:.1f} FPS",
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 100) if not confirmed else (0, 55, 255),
                2, cv2.LINE_AA)
    if recording:
        cv2.circle(out, (w-19, 19), 7, (0, 0, 255), -1)
    return out


def to_source(s):
    return int(s) if s.isdecimal() else s


def create_writer(path: Path, fps: float, w: int, h: int):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to start MP4 recording at: {path}")
    return writer


def main():
    args = parse_args()
    if args.pre < 0 or args.post <= 0 or args.min_area < 1:
        raise SystemExit("Invalid arguments: --pre >= 0, --post > 0, --min-area >= 1")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(to_source(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Can't open camera/source '{args.source}'. Try --source 1, or check camera permissions.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    fps_camera = cap.get(cv2.CAP_PROP_FPS)
    record_fps = args.fps or (fps_camera if 3 <= fps_camera <= 120 else 20.)
    buffer = deque(maxlen=max(1, int(args.pre * record_fps)))
    mode = args.mode
    sensitivity = args.sensitivity
    hits = deque(maxlen=4)
    no_hits = 0
    armed = True
    capture = None
    capture_end = 0
    event_dir = None
    count = 0
    start = time.monotonic()
    last_wall = start
    print(f"[DOLOOP] Source: {args.source} | mode: {mode} | recorder: {record_fps:.1f} FPS")
    print(f"[DOLOOP] Captures folder: {out_dir.resolve()}")
    if not args.no_gui:
        print("Keys: q=quit, 1=backlight, 2=darkfield, 3=auto, +/-=sensitivity, s=snapshot")
    try:
        while True:
            ret, original = cap.read()
            if not ret:
                print("[DOLOOP] End of input / camera disconnected")
                break
            if args.max_width and original.shape[1] > args.max_width:
                ratio = args.max_width / original.shape[1]
                original = cv2.resize(original, (args.max_width, max(1, int(original.shape[0] * ratio))), interpolation=cv2.INTER_AREA)
            original = np.ascontiguousarray(original)
            count += 1
            detected, mask, resolved_mode = local_anomaly_detector(original, mode, sensitivity, args.min_area)
            has_hit = len(detected) > 0
            hits.append(int(has_hit))
            no_hits = (no_hits + 1) if not has_hit else 0
            if no_hits >= 8:
                armed = True
            confirmed = sum(hits) >= 3 and has_hit
            now = time.monotonic()
            elapsed = max(.001, now - start)
            live_fps = count / elapsed
            annotated = annotate(original, detected, live_fps, resolved_mode, sensitivity, confirmed,
                                 capture is not None)
            if confirmed and armed and capture is None:
                armed = False
                event_dir = out_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                event_dir.mkdir(parents=True, exist_ok=False)
                cv2.imwrite(str(event_dir / "frame.jpg"), original)
                cv2.imwrite(str(event_dir / "detected.jpg"), annotated)
                cv2.imwrite(str(event_dir / "mask.png"), mask)
                (event_dir / "event.json").write_text(json.dumps({
                    "time": datetime.now().isoformat(timespec="seconds"), "source": args.source,
                    "mode": resolved_mode, "sensitivity": sensitivity,
                    "candidate_count": len(detected), "candidates": detected,
                    "warning": "Unverified optical anomalies, not classified manufacturing defects"
                }, indent=2), encoding="utf8")
                h, w = annotated.shape[:2]
                capture = create_writer(event_dir / "clip.mp4", record_fps, w, h)
                for old in buffer:
                    decoded = cv2.imdecode(np.frombuffer(old, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if decoded is not None:
                        capture.write(decoded)
                capture_end = now + args.post
                print(f"\a[ALERT] {len(detected)} candidate(s). Saving -> {event_dir}", flush=True)
            if capture is not None:
                capture.write(annotated)
                if now >= capture_end:
                    capture.release()
                    capture = None
                    print(f"[SAVED] {event_dir / 'clip.mp4'}", flush=True)
            # JPEG-buffered pre-event frames keep RAM low during long-running monitoring.
            ok_jpg, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if ok_jpg:
                buffer.append(jpg.tobytes())
            if not args.no_gui:
                h, w = annotated.shape[:2]
                mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                cv2.putText(mask_color, "CANDIDATE MASK (white)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 255, 255), 2, cv2.LINE_AA)
                view = np.hstack((annotated, mask_color))
                cv2.imshow("Doloop | LIVE Inspection - q to quit", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("1"):
                    mode = "backlight"
                if key == ord("2"):
                    mode = "darkfield"
                if key == ord("3"):
                    mode = "auto"
                if key in (ord("+"), ord("=")):
                    sensitivity = min(5, sensitivity+1)
                if key == ord("-"):
                    sensitivity = max(1, sensitivity-1)
                if key == ord("s"):
                    fn = out_dir / f"manual_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(fn), annotated)
                    print(f"[SNAPSHOT] {fn}")
            if args.max_frames and count >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("[DOLOOP] Stopped by operator")
    finally:
        if capture is not None:
            capture.release()
            print(f"[SAVED] Partial event clip at {event_dir / 'clip.mp4'}")
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
    print(f"[DOLOOP] Finished {count} frames")


if __name__ == "__main__":
    main()
