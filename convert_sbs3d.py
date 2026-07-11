#!/usr/bin/env python3
"""
2D → Full SBS 3D converter using Depth-Anything V2.
Target: XREAL One S (Micro-OLED, 16:10 display, 1200p per eye)
Output: Full-SBS 3840×1080 — 1920×1080 per eye (16:9 content letterboxed
        to the 1920×1200 display, which is the recommended format for this device).
Usage: python convert_sbs3d.py "/path/to/movie.mkv" [model-id]
"""

import subprocess, sys, os, threading, json, shutil, signal, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import torch
from PIL import Image
from queue import Queue
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────
EYE_W     = 1920   # per-eye width  — Full-SBS for XREAL One S
EYE_H     = 1080   # per-eye height → total output: 3840×1080 (16:9 content)
DISPARITY = 28     # parallax strength in pixels — increase for more depth pop

# WARP_MODE:
#   "splat"  — forward DIBR warp with z-buffer + disocclusion inpainting (recommended,
#              fixes edge stretching/ghosting at depth boundaries)
#   "remap"  — legacy backward remap (faster, but rubber-sheets at edges)
WARP_MODE = "splat"

# EYE_SHIFT_MODE:
#   "dual"   — both eyes warp by ±DISPARITY (legacy behaviour, symmetric around
#              the source frame, but doubles the stretch/disocclusion at each edge)
#   "single" — left eye stays as the untouched source frame, right eye warps by the
#              full 2×DISPARITY (halves total distortion for the same depth pop)
EYE_SHIFT_MODE = "dual"

INPAINT_RADIUS = 3  # px, for disocclusion hole-filling in "splat" mode

# Blends each frame's normalized depth with the previous frame's (EMA) before
# warping — reduces flicker/shimmer, at the cost of a little depth lag on fast
# motion or scene cuts (no optical-flow alignment, so it's a simple blend).
TEMPORAL_SMOOTHING = True
TEMPORAL_ALPHA     = 0.35   # 1.0 = no smoothing, lower = smoother but more lag

# Default model (overridden by second CLI arg, e.g. from the .command launcher)
DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Large-hf"

# Batch size per model — larger batches keep the GPU more saturated.
# M2 Max / 64 GB unified RAM can handle these comfortably.
MODEL_BATCH_SIZES = {
    "depth-anything/Depth-Anything-V2-Small-hf": 16,
    "depth-anything/Depth-Anything-V2-Base-hf":  8,
    "depth-anything/Depth-Anything-V2-Large-hf": 8,
    "apple/DepthPro-hf":                         2,  # heavier multi-scale ViT — start small, tune up
}
DEFAULT_BATCH_SIZE = 8
# ────────────────────────────────────────────────────────────────────────────

# Precomputed coordinate maps (built once, reused every frame)
_XS = np.tile(np.arange(EYE_W, dtype=np.float32), (EYE_H, 1))
_YS = np.tile(np.arange(EYE_H, dtype=np.float32).reshape(-1, 1), (1, EYE_W))
_XS_I = _XS.astype(np.int32)
_ROW_OFFSET = (np.arange(EYE_H, dtype=np.int64) * EYE_W)[:, None]  # row*W, for flat indexing


# ── Resume / pause state ─────────────────────────────────────────────────────
# Each run writes its own segment file (video+audio muxed) rather than the
# final output directly. On pause, the segment produced so far is kept and
# recorded in progress.json; on the run that reaches true EOF, all segments
# for this file are stitched (or renamed, if there's only one) into the
# final output. Keyed by a hash of the input path so two different source
# files that happen to share a basename don't collide.
def _progress_key(input_file, base):
    digest = hashlib.md5(os.path.abspath(input_file).encode()).hexdigest()[:8]
    return f"{base}_{digest}"


def _progress_dir(input_file, base):
    return os.path.expanduser(f"~/Downloads/.sbs3d_progress/{_progress_key(input_file, base)}")


def load_progress(input_file, base):
    path = os.path.join(_progress_dir(input_file, base), "progress.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def save_progress(input_file, base, data):
    d = _progress_dir(input_file, base)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "progress.json"), "w") as f:
        json.dump(data, f, indent=2)


def clear_progress(input_file, base):
    d = _progress_dir(input_file, base)
    if os.path.isdir(d):
        shutil.rmtree(d)


def finalize_output(segments, output_file):
    """Stitches per-run segment files into the final output. A single segment
    (i.e. the conversion finished without ever being paused) is just renamed —
    no re-encode needed."""
    if len(segments) == 1:
        shutil.move(segments[0], output_file)
        return
    list_path = os.path.join(os.path.dirname(segments[0]), "concat_list.txt")
    with open(list_path, "w") as f:
        for seg in segments:
            f.write(f"file '{seg}'\n")
    r = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", output_file],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        print("  Error stitching segments together:")
        print(r.stderr)
        sys.exit(1)
# ────────────────────────────────────────────────────────────────────────────


def get_video_meta(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate",
         "-of", "csv=p=0", path],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        print(f"Error: '{path}' isn't a readable video file.")
        print(f"ffprobe said: {r.stderr.strip()}")
        sys.exit(1)
    fps_frac = r.stdout.strip().strip(",")   # e.g. "24000/1001" — kept exact for ffmpeg
    num, den = fps_frac.split("/")
    fps = float(num) / float(den)

    r2 = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True
    )
    duration = float(r2.stdout.strip().strip(","))
    total = int(duration * fps)
    return fps, fps_frac, total


def guided_filter(p, guide_bgr, radius=8, eps=1e-4):
    """Edge-preserving guided filter — smooths depth while snapping to RGB edges."""
    I = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_I  = cv2.boxFilter(I,     cv2.CV_32F, ksize)
    mean_p  = cv2.boxFilter(p,     cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ksize)
    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, ksize)

    cov_Ip = mean_Ip - mean_I * mean_p
    var_I  = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    return np.clip(mean_a * I + mean_b, 0.0, 1.0)


def _remap_eye(frame_bgr, depth_f32, disparity, direction):
    """Legacy backward remap — cheap, but rubber-sheets/stretches texture across
    depth discontinuities instead of revealing disoccluded background."""
    d = depth_f32 * disparity * direction
    return cv2.remap(frame_bgr, (_XS + d).astype(np.float32), _YS,
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _splat_eye(frame_bgr, depth_f32, disparity, direction):
    """Forward DIBR warp: scatters each source pixel to its disparity-shifted
    destination, resolving overlaps with a per-row z-buffer (nearest/highest-depth
    pixel wins). Destinations no source pixel reaches are true disocclusions —
    marked as holes and filled by inpainting, rather than being smeared/stretched."""
    H, W = depth_f32.shape
    dx = np.round(depth_f32 * disparity * direction).astype(np.int32)
    dest_x = np.clip(_XS_I + dx, 0, W - 1)
    flat_dest = (_ROW_OFFSET + dest_x).ravel()
    flat_depth = depth_f32.ravel()

    depth_buf = np.full(H * W, -1.0, dtype=np.float32)
    np.maximum.at(depth_buf, flat_dest, flat_depth)
    winner = flat_depth >= depth_buf[flat_dest]

    out = np.zeros((H * W, 3), dtype=frame_bgr.dtype)
    out[flat_dest[winner]] = frame_bgr.reshape(-1, 3)[winner]
    filled = np.zeros(H * W, dtype=bool)
    filled[flat_dest[winner]] = True

    hole_mask = (~filled).reshape(H, W)
    warped = out.reshape(H, W, 3)
    if hole_mask.any():
        warped = cv2.inpaint(warped, (hole_mask * np.uint8(255)), INPAINT_RADIUS, cv2.INPAINT_TELEA)
    return warped


def make_sbs(frame_bgr, depth_f32, disparity):
    warp_eye = _splat_eye if WARP_MODE == "splat" else _remap_eye

    if EYE_SHIFT_MODE == "single":
        L = frame_bgr
        R = warp_eye(frame_bgr, depth_f32, disparity * 2, +1)
    else:
        L = warp_eye(frame_bgr, depth_f32, disparity, -1)
        R = warp_eye(frame_bgr, depth_f32, disparity, +1)
    return np.hstack([L, R])


_prev_depth01 = None  # temporal EMA state — only ever touched sequentially in the main thread


def normalize_and_smooth_batch(depths_np):
    """Sequential (main-thread) step: per-frame min/max normalize + resize, then
    blend with the previous frame's depth (EMA) for temporal stability. Must run
    in strict frame order, which is why it happens before frames fan out to the
    CPU thread pool rather than inside sbs_worker."""
    global _prev_depth01
    out = []
    for raw in depths_np:
        mn, mx = raw.min(), raw.max()
        d01 = (raw - mn) / (mx - mn + 1e-8)
        d01 = cv2.resize(d01, (EYE_W, EYE_H), interpolation=cv2.INTER_LINEAR)
        if TEMPORAL_SMOOTHING and _prev_depth01 is not None:
            d01 = TEMPORAL_ALPHA * d01 + (1 - TEMPORAL_ALPHA) * _prev_depth01
        _prev_depth01 = d01
        out.append(d01)
    return out


def sbs_worker(frame, depth01, disparity):
    """Runs on a CPU thread: guided filter → SBS warp. Returns SBS frame."""
    d_filtered = guided_filter(depth01, frame)
    return make_sbs(frame, d_filtered, disparity)


def reader_thread(reader_proc, frame_bytes, queue):
    while True:
        raw = reader_proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            queue.put(None)
            break
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((EYE_H, EYE_W, 3)).copy()
        queue.put(frame)


def writer_thread(writer_proc, queue):
    while True:
        sbs = queue.get()
        if sbs is None:
            break
        try:
            writer_proc.stdin.write(sbs.tobytes())
        except BrokenPipeError:
            break


def run_inference(model, processor, batch, device):
    rgbs   = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in batch]
    inputs = processor(images=rgbs, return_tensors="pt").to(device)
    with torch.no_grad():
        depths = model(**inputs).predicted_depth
    return depths.cpu().float().numpy()


def main():
    if len(sys.argv) < 2:
        print("Usage: python convert_sbs3d.py <input_file> [model-id]")
        sys.exit(1)

    input_file  = sys.argv[1]
    model_id    = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL
    batch_size  = MODEL_BATCH_SIZES.get(model_id, DEFAULT_BATCH_SIZE)

    base        = os.path.splitext(os.path.basename(input_file))[0]
    output_file = os.path.expanduser(f"~/Downloads/{base}_SBS_3D.mkv")

    if not os.path.isfile(input_file):
        print(f"Error: file not found: {input_file}")
        sys.exit(1)

    config_snapshot = {
        "model_id": model_id,
        "disparity": DISPARITY,
        "eye_w": EYE_W,
        "eye_h": EYE_H,
        "warp_mode": WARP_MODE,
        "eye_shift_mode": EYE_SHIFT_MODE,
    }

    start_frame = 0
    segments    = []

    prog = load_progress(input_file, base)
    if prog:
        if prog.get("config") != config_snapshot:
            print("  Found a paused conversion for this file, but the model/quality")
            print("  settings have changed since then. Resuming would produce an")
            print("  inconsistent video, so that progress will be discarded.\n")
            clear_progress(input_file, base)
        else:
            done, total = prog["completed_frames"], prog["total_frames"]
            pct = (100 * done / total) if total else 0
            print(f"  Found a paused conversion: {done:,}/{total:,} frames ({pct:.1f}%).")
            resp = input("  Resume from where you left off? [Y/n]: ").strip().lower()
            if resp in ("", "y", "yes"):
                start_frame = done
                segments    = list(prog["segments"])
                print(f"  Resuming at frame {start_frame:,}.\n")
            else:
                confirm = input("  Discard the paused progress and start over? [y/N]: ").strip().lower()
                if confirm in ("y", "yes"):
                    clear_progress(input_file, base)
                else:
                    print("  Exiting without changes.")
                    sys.exit(0)

    device     = "mps" if torch.backends.mps.is_available() else "cpu"
    cpu_cores  = os.cpu_count() or 4
    torch.set_num_threads(cpu_cores)

    print("=" * 60)
    print("  2D → SBS 3D Converter  (XREAL One S — Full SBS 3840×1080)")
    print("=" * 60)
    print(f"  Input   : {input_file}")
    print(f"  Output  : {output_file}")
    print(f"  Device  : {device}  |  CPU cores: {cpu_cores}  |  Batch: {batch_size}")
    print()

    fps, fps_frac, total_frames = get_video_meta(input_file)
    print(f"  FPS     : {fps_frac} ({fps:.4f})   Frames: {total_frames:,}")
    print()

    print(f"  Loading model: {model_id} ...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model_obj = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
    print("  Model ready.\n")

    vtb_check = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True, text=True
    )
    use_vtb = "hevc_videotoolbox" in vtb_check.stdout
    encoder_args = (
        ["-c:v", "hevc_videotoolbox", "-q:v", "65", "-tag:v", "hvc1"]
        if use_vtb else
        ["-c:v", "libx265", "-crf", "20", "-preset", "faster",
         "-threads", str(cpu_cores)]
    )
    print(f"  Encoder : {'hevc_videotoolbox (hardware)' if use_vtb else 'libx265 (software)'}\n")

    # Input-seeking (fast, and frame-accurate by default in modern ffmpeg) so a
    # resumed run skips both the decoded video and the muxed audio to the same point.
    seek_time = start_frame / fps if start_frame else 0.0

    reader_cmd = ["ffmpeg", "-threads", str(cpu_cores)]
    if start_frame:
        reader_cmd += ["-ss", f"{seek_time:.6f}"]
    reader_cmd += [
        "-i", input_file,
        "-vf", f"scale={EYE_W}:{EYE_H}:flags=lanczos",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"
    ]
    reader = subprocess.Popen(reader_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    prog_dir = _progress_dir(input_file, base)
    os.makedirs(prog_dir, exist_ok=True)
    segment_path = os.path.join(prog_dir, f"segment_{len(segments) + 1:03d}.mkv")

    writer_cmd = ["ffmpeg", "-y",
                  "-f", "rawvideo", "-pix_fmt", "bgr24",
                  "-s", f"{EYE_W * 2}x{EYE_H}", "-r", fps_frac,   # exact fraction, not float
                  "-i", "pipe:0"]
    if start_frame:
        writer_cmd += ["-ss", f"{seek_time:.6f}"]
    writer_cmd += ["-i", input_file, "-map", "0:v:0", "-map", "1:a?"]
    writer_cmd += encoder_args + ["-c:a", "copy", "-shortest", segment_path]
    writer = subprocess.Popen(writer_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frame_bytes = EYE_W * EYE_H * 3
    in_queue  = Queue(maxsize=batch_size * 4)
    out_queue = Queue(maxsize=batch_size * 4)

    rt = threading.Thread(target=reader_thread, args=(reader, frame_bytes, in_queue), daemon=True)
    wt = threading.Thread(target=writer_thread, args=(writer, out_queue), daemon=True)
    rt.start()
    wt.start()

    pause_requested = threading.Event()

    def _pause_listener():
        while not pause_requested.is_set():
            try:
                line = input()
            except (EOFError, RuntimeError):
                return
            if line.strip().lower() in ("p", "pause"):
                pause_requested.set()
                print("\n  Pause requested — finishing the current batch, then saving progress...")
                return

    def _signal_pause(signum, _frame):
        if pause_requested.is_set():
            print("\n  Force quitting — the in-progress batch may not be saved.")
            os._exit(1)
        pause_requested.set()
        print("\n  Pause requested (Ctrl+C) — finishing the current batch, then saving progress...")

    signal.signal(signal.SIGINT, _signal_pause)
    signal.signal(signal.SIGTERM, _signal_pause)
    threading.Thread(target=_pause_listener, daemon=True).start()

    print("  Tip: type 'p' + Enter at any time to pause and save your progress.\n")

    pbar = tqdm(
        total=total_frames,
        initial=start_frame,
        unit="fr",
        desc="  Converting",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    )

    batch               = []
    prev_futures        = []   # futures from previous GPU batch, drained in submission order
    completed_normally  = False

    try:
        with ThreadPoolExecutor(max_workers=cpu_cores) as pool:
            while True:
                if pause_requested.is_set():
                    break

                frame = in_queue.get()
                if frame is None:
                    completed_normally = True
                    break
                batch.append(frame)

                if len(batch) >= batch_size:
                    depths_np = run_inference(model_obj, processor, batch, device)
                    depths01  = normalize_and_smooth_batch(depths_np)

                    # Submit current batch to CPU threads (non-blocking)
                    curr_futures = [
                        pool.submit(sbs_worker, batch[i], depths01[i], DISPARITY)
                        for i in range(len(batch))
                    ]

                    # Drain previous batch in submission order — guarantees frame ordering.
                    # GPU runs current batch concurrently with this drain (CPU/GPU overlap).
                    for f in prev_futures:
                        out_queue.put(f.result())
                        pbar.update(1)

                    prev_futures = curr_futures
                    batch = []

            # Flush partial final batch
            if batch:
                depths_np = run_inference(model_obj, processor, batch, device)
                depths01  = normalize_and_smooth_batch(depths_np)
                curr_futures = [
                    pool.submit(sbs_worker, batch[i], depths01[i], DISPARITY)
                    for i in range(len(batch))
                ]
                for f in prev_futures:
                    out_queue.put(f.result())
                    pbar.update(1)
                prev_futures = curr_futures

            # Drain the final batch
            for f in prev_futures:
                out_queue.put(f.result())
                pbar.update(1)

    finally:
        pbar.close()
        out_queue.put(None)
        wt.join()
        if reader.poll() is None:
            reader.terminate()
        reader.stdout.close()
        reader.wait()
        try:
            writer.stdin.close()
        except Exception:
            pass
        writer.wait()

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    new_completed = pbar.n
    segments.append(segment_path)

    print()
    print("=" * 60)
    if completed_normally:
        if len(segments) > 1:
            print("  Stitching segments into the final file...")
        finalize_output(segments, output_file)
        clear_progress(input_file, base)
        print(f"  Done! Saved to: {output_file}")
    else:
        save_progress(input_file, base, {
            "config": config_snapshot,
            "completed_frames": new_completed,
            "total_frames": total_frames,
            "segments": segments,
        })
        pct = (100 * new_completed / total_frames) if total_frames else 0
        print(f"  Paused at {new_completed:,}/{total_frames:,} frames ({pct:.1f}%).")
        print("  Run the converter again on the same file to resume.")
    print("=" * 60)


if __name__ == "__main__":
    main()
