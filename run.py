"""
run.py — Real-time detection CLI

Usage:
  # Network-layer mode (hooks into live call traffic)
  python run.py --mode network --iface eth0 --onnx_dir onnx_models/

  # Webcam demo (test without network traffic)
  python run.py --mode webcam --onnx_dir onnx_models/

  # Single video file analysis
  python run.py --mode file --input path/to/call_recording.mp4 --onnx_dir onnx_models/
"""

import argparse
import json
import logging
import time
import numpy as np
import cv2
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def resolve_onnx_paths(onnx_dir: str, quantized: bool = True) -> dict:
    """Find ONNX model files. Prefers INT8 quantized if available."""
    d = Path(onnx_dir)
    suffix = "_int8.onnx" if quantized else ".onnx"
    paths = {}
    for name in ("visual", "audio", "sync", "fusion"):
        fname = f"{name}_encoder{suffix}" if name != "fusion" else f"fusion_model{suffix}"
        fpath = d / fname
        if not fpath.exists():
            # Fall back to full-precision
            fpath = d / fname.replace("_int8", "")
        if not fpath.exists():
            raise FileNotFoundError(f"ONNX model not found: {fpath}")
        paths[name] = str(fpath)
    return paths


def print_result(result):
    """Pretty-print a DetectionResult to stdout."""
    flags = result.modality_flags
    status = "⚠️  FAKE" if result.fake_prob >= 0.65 else "✓  REAL"
    label_map = {
        0: "real",
        1: "deepfake video + real audio",
        2: "real video + synthetic audio",
        3: "deepfake video + synthetic audio",
    }
    print(
        f"\r{status} | "
        f"P(fake)={result.fake_prob:.1%} | "
        f"type={label_map.get(result.label, '?')} | "
        f"video_anom={flags.get('video_anomaly', 0):.3f} "
        f"audio_anom={flags.get('audio_anomaly', 0):.3f} "
        f"sync_anom={flags.get('sync_anomaly', 0):.3f} | "
        f"lat={result.latency_ms:.0f}ms",
        end="", flush=True,
    )


def run_network_mode(args):
    from realtime.detector import RealtimeDeepfakeDetector
    paths = resolve_onnx_paths(args.onnx_dir)
    detector = RealtimeDeepfakeDetector(
        onnx_paths=paths,
        on_result=print_result,
        use_gpu=not args.cpu,
    )
    log.info(f"Starting network capture on interface: {args.iface}")
    try:
        detector.start(iface=args.iface)
    except KeyboardInterrupt:
        detector.stop()


def run_webcam_mode(args):
    from realtime.detector import run_webcam_demo
    paths = resolve_onnx_paths(args.onnx_dir)
    run_webcam_demo(paths, threshold=args.threshold)


def run_file_mode(args):
    """Analyse a recorded video file frame-by-frame."""
    from realtime.detector import SlidingWindowBuffer, ONNXInferencePipeline, MediaFrame
    from onnx_export.exporter import create_ort_sessions
    import soundfile as sf

    paths    = resolve_onnx_paths(args.onnx_dir)
    sessions = create_ort_sessions(paths, use_gpu=not args.cpu)
    pipeline = ONNXInferencePipeline(sessions)
    buf      = SlidingWindowBuffer()

    cap = cv2.VideoCapture(args.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_idx = 0
    results = []

    log.info(f"Analysing: {args.input}")

    # Try to extract audio alongside video
    audio_data = None
    try:
        import subprocess, tempfile, os
        tmp_wav = tempfile.mktemp(suffix=".wav")
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error",
             "-i", args.input, "-ar", "16000", "-ac", "1", tmp_wav],
            check=True, timeout=60,
        )
        audio_data, _ = sf.read(tmp_wav)
        os.unlink(tmp_wav)
        log.info(f"Extracted audio: {len(audio_data)} samples")
    except Exception as e:
        log.warning(f"Audio extraction failed: {e} — running video-only")

    audio_sr = 16000
    chunk_size = int(audio_sr / fps)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts_ms = (frame_idx / fps) * 1000

        # Push video frame
        buf.push(MediaFrame(timestamp_ms=ts_ms, frame_bgr=frame))

        # Push corresponding audio chunk if available
        if audio_data is not None:
            start = int((frame_idx / fps) * audio_sr)
            chunk = audio_data[start: start + chunk_size].astype(np.float32)
            if len(chunk) > 0:
                buf.push(MediaFrame(timestamp_ms=ts_ms, audio_pcm=chunk))

        clip = buf.emit(ts_ms)
        if clip:
            result = pipeline.run(clip)
            results.append({
                "timestamp_sec": ts_ms / 1000,
                "fake_prob": result.fake_prob,
                "label": result.label,
                "latency_ms": result.latency_ms,
                **result.modality_flags,
            })
            print_result(result)

        frame_idx += 1

    cap.release()

    # Save results JSON
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))
        print(f"\n\nResults saved to: {args.output}")

    # Summary
    if results:
        fake_probs = [r["fake_prob"] for r in results]
        print(f"\n\n{'='*50}")
        print(f"File: {args.input}")
        print(f"Clips analysed: {len(results)}")
        print(f"Mean P(fake):   {np.mean(fake_probs):.3f}")
        print(f"Max  P(fake):   {np.max(fake_probs):.3f}")
        print(f"Verdict:        {'⚠️  LIKELY FAKE' if np.mean(fake_probs) > 0.5 else '✓  LIKELY REAL'}")
        print(f"{'='*50}")


def main():
    p = argparse.ArgumentParser(description="Deepfake Detector")
    p.add_argument("--mode",      required=True, choices=["network", "webcam", "file"])
    p.add_argument("--onnx_dir",  default="onnx_models/", help="Directory with .onnx files")
    p.add_argument("--iface",     default="eth0",          help="Network interface (network mode)")
    p.add_argument("--input",     default=None,            help="Input video file (file mode)")
    p.add_argument("--output",    default=None,            help="Output JSON path (file mode)")
    p.add_argument("--threshold", type=float, default=0.65,help="Fake detection threshold")
    p.add_argument("--cpu",       action="store_true",     help="Force CPU inference")
    args = p.parse_args()

    if args.mode == "network":
        run_network_mode(args)
    elif args.mode == "webcam":
        run_webcam_mode(args)
    elif args.mode == "file":
        if not args.input:
            p.error("--input required for file mode")
        run_file_mode(args)


if __name__ == "__main__":
    main()
