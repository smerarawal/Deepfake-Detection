"""
Real-Time Detection Engine — Network Layer

Hooks into live video call streams at the network layer:
  1. Packet capture (pyshark / scapy) → RTP/SRTP media packets
  2. Media demux → raw video frames + audio PCM
  3. Sliding window buffer → aligned (frames, audio, lips) clips
  4. Async inference queue → ONNX runtime
  5. Detection output → P(fake) score + per-modality flags

Supports: WebRTC (Chrome/Firefox), Zoom (custom RTP), MS Teams
"""

import asyncio
import time
import queue
import threading
import logging
import numpy as np
import cv2
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable
import onnxruntime as ort

log = logging.getLogger(__name__)


# =========================================================
# Data structures
# =========================================================

@dataclass
class MediaFrame:
    timestamp_ms: float
    frame_bgr: Optional[np.ndarray] = None   # (H, W, 3) or None
    audio_pcm: Optional[np.ndarray] = None   # (samples,)  16kHz mono


@dataclass
class DetectionResult:
    timestamp_ms: float
    fake_prob: float
    label: int                # 0=real, 1/2/3=fake type
    modality_flags: dict = field(default_factory=dict)
    # {"video_anomaly": float, "audio_anomaly": float, "sync_anomaly": float}
    latency_ms: float = 0.0


# =========================================================
# Sliding Window Buffer
# =========================================================

class SlidingWindowBuffer:
    """
    Accumulates MediaFrames and emits aligned clips at a fixed cadence.

    clip_frames:   number of video frames per clip (e.g. 16)
    clip_audio_sr: audio sample rate (16000)
    clip_dur_sec:  total clip duration in seconds (e.g. 1.6)
    stride_sec:    how often to emit a new clip (e.g. 0.5 → 2 Hz)
    """

    def __init__(
        self,
        clip_frames: int = 16,
        clip_audio_sr: int = 16000,
        clip_dur_sec: float = 1.6,
        stride_sec: float = 0.5,
        lip_size: int = 96,
        frame_size: int = 224,
    ):
        self.clip_frames   = clip_frames
        self.audio_sr      = clip_audio_sr
        self.clip_samples  = int(clip_audio_sr * clip_dur_sec)
        self.stride_ms     = stride_sec * 1000
        self.lip_size      = lip_size
        self.frame_size    = frame_size

        self._video_buf: deque = deque(maxlen=128)
        self._audio_buf: deque = deque(maxlen=self.clip_samples * 4)
        self._last_emit_ms: float = 0.0

    def push(self, mf: MediaFrame):
        if mf.frame_bgr is not None:
            self._video_buf.append((mf.timestamp_ms, mf.frame_bgr))
        if mf.audio_pcm is not None:
            self._audio_buf.extend(mf.audio_pcm.tolist())

    def ready(self, now_ms: float) -> bool:
        has_video = len(self._video_buf) >= self.clip_frames
        has_audio = len(self._audio_buf) >= self.clip_samples
        time_ok   = (now_ms - self._last_emit_ms) >= self.stride_ms
        return has_video and has_audio and time_ok

    def emit(self, now_ms: float) -> Optional[dict]:
        """Returns a dict with numpy arrays ready for ONNX inference."""
        if not self.ready(now_ms):
            return None
        self._last_emit_ms = now_ms

        # Sample evenly-spaced frames from buffer
        buf_list = list(self._video_buf)
        indices = np.linspace(0, len(buf_list) - 1, self.clip_frames, dtype=int)
        frames_raw = [buf_list[i][1] for i in indices]

        frames  = np.stack([
            cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (self.frame_size, self.frame_size))
            for f in frames_raw
        ]).astype(np.float32) / 255.0                          # (T, H, W, 3)
        frames  = frames.transpose(0, 3, 1, 2)[np.newaxis]    # (1, T, 3, H, W)

        # Latest audio chunk
        audio_arr = np.array(list(self._audio_buf)[-self.clip_samples:], dtype=np.float32)
        audio = audio_arr[np.newaxis, np.newaxis]              # (1, 1, samples)

        # Extract lip crops
        lip_frames = self._extract_lips(frames_raw)            # (1, T, 1, 96, 96)

        return {"frames": frames, "audio": audio, "lip_seq": lip_frames}

    def _extract_lips(self, frames_bgr: list) -> np.ndarray:
        """Quick lip crop for real-time — uses centre-lower-face heuristic."""
        crops = []
        for frame in frames_bgr:
            h, w = frame.shape[:2]
            lip = frame[int(h * 0.58): int(h * 0.82), int(w * 0.25): int(w * 0.75)]
            gray = cv2.cvtColor(lip, cv2.COLOR_BGR2GRAY)
            crops.append(cv2.resize(gray, (self.lip_size, self.lip_size)).astype(np.float32) / 255.0)
        arr = np.stack(crops)[:, np.newaxis]                   # (T, 1, H, W)
        return arr[np.newaxis]                                  # (1, T, 1, H, W)


# =========================================================
# ONNX Inference Pipeline
# =========================================================

class ONNXInferencePipeline:
    """
    Runs the 4-model ONNX pipeline:
      frames → visual_enc  → vt
      audio  → audio_enc   → at
      lips   → sync_enc    → st
      vt,at,st → fusion   → (logits, fake_prob)
    """

    def __init__(self, sessions: dict):
        self.visual  = sessions["visual"]
        self.audio   = sessions["audio"]
        self.sync    = sessions["sync"]
        self.fusion  = sessions["fusion"]

    def run(self, clip: dict) -> DetectionResult:
        t0 = time.perf_counter()

        # Encoder inference
        vt = self.visual.run(None, {"frames":        clip["frames"]})[0]
        at = self.audio.run( None, {"audio_waveform": clip["audio"]})[0]
        st = self.sync.run(  None, {"lip_frames":    clip["lip_seq"]})[0]

        # Fusion inference
        logits, fake_prob = self.fusion.run(
            None,
            {"visual_feat": vt, "audio_feat": at, "sync_feat": st}
        )

        label    = int(np.argmax(logits[0]))
        fp       = float(fake_prob[0])
        latency  = (time.perf_counter() - t0) * 1000

        # Per-modality anomaly scores (simple magnitude heuristics)
        modality_flags = {
            "video_anomaly": float(np.linalg.norm(vt) / (vt.size ** 0.5)),
            "audio_anomaly": float(np.linalg.norm(at) / (at.size ** 0.5)),
            "sync_anomaly":  float(np.mean(np.abs(
                vt[:, :st.shape[1]] - st[:, :vt.shape[1]]
            ))),
        }

        return DetectionResult(
            timestamp_ms=time.time() * 1000,
            fake_prob=fp,
            label=label,
            modality_flags=modality_flags,
            latency_ms=latency,
        )


# =========================================================
# Network Packet Capture (WebRTC / RTP)
# =========================================================

class RTPMediaCapture:
    """
    Captures RTP packets from a live interface and demuxes
    video (H.264/VP8/VP9) and audio (Opus/G.711) into raw frames.

    Usage:
        cap = RTPMediaCapture(iface="eth0", on_frame=callback)
        cap.start()
        ...
        cap.stop()
    """

    def __init__(
        self,
        iface: str = "lo",
        rtp_port_range: tuple = (10000, 60000),
        on_frame: Callable[[MediaFrame], None] = None,
        video_decode_backend: str = "ffmpeg",   # "ffmpeg" | "opencv"
    ):
        self.iface       = iface
        self.port_range  = rtp_port_range
        self.on_frame    = on_frame
        self._running    = False
        self._thread: Optional[threading.Thread] = None

        # Video decoder state
        self._video_decoder = None
        self._audio_sr = 16000

        # Try to import pyshark (needs tshark installed)
        try:
            import pyshark
            self._pyshark = pyshark
            log.info("Using pyshark for packet capture")
        except ImportError:
            self._pyshark = None
            log.warning("pyshark not found — install wireshark/tshark for network capture")

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        log.info(f"RTP capture started on {self.iface}")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)

    def _capture_loop(self):
        if self._pyshark is None:
            log.error("pyshark unavailable — cannot capture packets")
            return

        cap = self._pyshark.LiveCapture(
            interface=self.iface,
            bpf_filter=f"udp portrange {self.port_range[0]}-{self.port_range[1]}",
        )

        for pkt in cap.sniff_continuously():
            if not self._running:
                break
            try:
                self._process_packet(pkt)
            except Exception as e:
                log.debug(f"Packet parse error: {e}")

    def _process_packet(self, pkt):
        """Parse RTP packet and extract media payload."""
        if not hasattr(pkt, "rtp"):
            return

        rtp = pkt.rtp
        payload_type = int(rtp.p_type)
        payload = bytes.fromhex(rtp.payload.replace(":", ""))
        ts_ms = float(pkt.sniff_timestamp) * 1000

        # Audio payload types: 0=G.711u, 8=G.711a, 111=Opus
        if payload_type in (0, 8, 111):
            pcm = self._decode_audio(payload, payload_type)
            if pcm is not None and self.on_frame:
                self.on_frame(MediaFrame(timestamp_ms=ts_ms, audio_pcm=pcm))

        # Video payload types: 96-127 dynamic (typically H.264/VP8/VP9)
        elif 96 <= payload_type <= 127:
            frame = self._decode_video_nalu(payload)
            if frame is not None and self.on_frame:
                self.on_frame(MediaFrame(timestamp_ms=ts_ms, frame_bgr=frame))

    def _decode_audio(self, payload: bytes, pt: int) -> Optional[np.ndarray]:
        """Decode audio payload to 16kHz mono float32 PCM."""
        try:
            if pt in (0, 8):
                # G.711 u-law / a-law — 8kHz, 8-bit
                import audioop
                if pt == 0:
                    pcm16 = audioop.ulaw2lin(payload, 2)
                else:
                    pcm16 = audioop.alaw2lin(payload, 2)
                pcm = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
                # Upsample 8kHz → 16kHz
                pcm = np.repeat(pcm, 2)
            else:
                # Opus — decode with opuslib if available
                try:
                    import opuslib
                    dec = opuslib.Decoder(self._audio_sr, 1)
                    pcm16 = dec.decode(payload, 960)
                    pcm = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
                except ImportError:
                    return None
            return pcm
        except Exception:
            return None

    def _decode_video_nalu(self, payload: bytes) -> Optional[np.ndarray]:
        """
        Decode H.264 NAL unit to BGR frame using ffmpeg subprocess.
        In production replace with a proper H.264 RTP depacketizer + decoder.
        """
        try:
            import subprocess, tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".h264", delete=False) as f:
                f.write(b"\x00\x00\x00\x01")  # start code
                f.write(payload)
                tmp = f.name
            result = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error",
                 "-i", tmp, "-vframes", "1", "-f", "rawvideo",
                 "-pix_fmt", "bgr24", "-"],
                capture_output=True, timeout=0.1,
            )
            os.unlink(tmp)
            if result.returncode == 0 and result.stdout:
                data = np.frombuffer(result.stdout, dtype=np.uint8)
                # Reshape — assume 480p as fallback
                if data.size >= 640 * 480 * 3:
                    return data[:640*480*3].reshape(480, 640, 3)
        except Exception:
            pass
        return None


# =========================================================
# Full Real-Time Detection Service
# =========================================================

class RealtimeDeepfakeDetector:
    """
    Top-level service. Connects capture → buffer → inference → callbacks.

    Usage:
        detector = RealtimeDeepfakeDetector(
            onnx_paths={...},
            on_result=lambda r: print(f"Fake prob: {r.fake_prob:.2f}"),
        )
        detector.start(iface="eth0")
        # ... runs async ...
        detector.stop()
    """

    FAKE_THRESHOLD = 0.65   # P(fake) above this triggers alert

    def __init__(
        self,
        onnx_paths: dict,
        on_result: Callable[[DetectionResult], None] = None,
        use_gpu: bool = True,
        buffer_kwargs: dict = None,
    ):
        from onnx_export.exporter import create_ort_sessions
        sessions = create_ort_sessions(onnx_paths, use_gpu=use_gpu)
        self.pipeline = ONNXInferencePipeline(sessions)
        self.buffer   = SlidingWindowBuffer(**(buffer_kwargs or {}))
        self.on_result = on_result
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=32)
        self._running = False

    def start(self, iface: str = "lo"):
        self._running = True
        self._capture = RTPMediaCapture(iface=iface, on_frame=self._on_frame)
        self._capture.start()
        asyncio.run(self._inference_loop())

    def stop(self):
        self._running = False
        self._capture.stop()
        log.info("Detector stopped")

    def _on_frame(self, mf: MediaFrame):
        """Called from capture thread — push to buffer."""
        self.buffer.push(mf)
        now_ms = mf.timestamp_ms
        clip = self.buffer.emit(now_ms)
        if clip is not None:
            try:
                self._queue.put_nowait(clip)
            except asyncio.QueueFull:
                log.debug("Inference queue full — dropping clip")

    async def _inference_loop(self):
        log.info("Inference loop started")
        loop = asyncio.get_event_loop()
        while self._running:
            try:
                clip = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            # Run blocking ONNX inference in thread pool
            result = await loop.run_in_executor(None, self.pipeline.run, clip)

            log.info(
                f"[{result.timestamp_ms:.0f}ms] fake_prob={result.fake_prob:.3f} "
                f"label={result.label} latency={result.latency_ms:.1f}ms "
                f"flags={result.modality_flags}"
            )

            if self.on_result:
                self.on_result(result)

            if result.fake_prob >= self.FAKE_THRESHOLD:
                self._emit_alert(result)

    def _emit_alert(self, result: DetectionResult):
        """Hook point — integrate with your alerting system."""
        label_map = {
            0: "REAL",
            1: "FAKE (deepfake video)",
            2: "FAKE (synthetic audio)",
            3: "FAKE (deepfake video + synthetic audio)",
        }
        log.warning(
            f"⚠️  DEEPFAKE DETECTED | "
            f"{label_map.get(result.label, 'FAKE')} | "
            f"confidence={result.fake_prob:.1%} | "
            f"sync_anomaly={result.modality_flags.get('sync_anomaly', 0):.3f}"
        )


# =========================================================
# Standalone test mode (webcam + microphone)
# =========================================================

def run_webcam_demo(onnx_paths: dict, threshold: float = 0.65):
    """
    Test the inference pipeline on local webcam + mic without network capture.
    Useful for validation before deploying in network-layer mode.
    """
    from onnx_export.exporter import create_ort_sessions
    sessions = create_ort_sessions(onnx_paths, use_gpu=False)
    pipeline = ONNXInferencePipeline(sessions)
    buf = SlidingWindowBuffer()

    cap = cv2.VideoCapture(0)
    log.info("Webcam demo started — press Q to quit")

    try:
        import sounddevice as sd
        audio_sr = 16000
        chunk_size = 1600   # 100ms chunks

        def audio_callback(indata, frames, time_info, status):
            mono = indata[:, 0].copy()
            buf.push(MediaFrame(timestamp_ms=time.time() * 1000, audio_pcm=mono))

        stream = sd.InputStream(
            samplerate=audio_sr, channels=1,
            blocksize=chunk_size, callback=audio_callback,
        )
        stream.start()
    except ImportError:
        log.warning("sounddevice not installed — audio channel will be silent")
        stream = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        buf.push(MediaFrame(timestamp_ms=time.time() * 1000, frame_bgr=frame))

        now_ms = time.time() * 1000
        clip = buf.emit(now_ms)
        if clip:
            result = pipeline.run(clip)
            color  = (0, 0, 220) if result.fake_prob >= threshold else (0, 200, 0)
            label  = f"FAKE {result.fake_prob:.1%}" if result.fake_prob >= threshold else f"REAL {1-result.fake_prob:.1%}"
            cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)
            cv2.putText(frame, f"latency: {result.latency_ms:.0f}ms", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Deepfake Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    if stream:
        stream.stop()
