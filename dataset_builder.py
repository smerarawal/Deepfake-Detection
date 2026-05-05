"""
Stage 0: Dataset Strategy
Builds aligned pseudo-multimodal samples from FaceForensics++, DFDC, ASVspoof.

Label scheme:
  0 = REAL  (real_video + real_audio)
  1 = FAKE  (deepfake_video + real_audio)
  2 = FAKE  (real_video + synth_audio)
  3 = FAKE  (deepfake_video + synth_audio)
"""

import os, json, random
from pathlib import Path
from typing import Literal
from dataclasses import dataclass, field
import cv2
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


@dataclass
class SampleEntry:
    video_path: str
    audio_path: str
    label: int          # 0=real, 1/2/3=fake (see scheme above)
    modality_flags: dict = field(default_factory=dict)
    # {"video_fake": bool, "audio_fake": bool}


class PseudoMultimodalDataset(Dataset):
    """
    Reads a manifest JSON and returns temporally-aligned
    (video_frames, audio_chunk, lip_frames) triplets.

    Expected manifest format:
    [
      {
        "video": "path/to/video.mp4",
        "audio": "path/to/audio.wav",   # optional; extracted if absent
        "label": 0,
        "video_fake": false,
        "audio_fake": false
      }, ...
    ]
    """

    def __init__(
        self,
        manifest_path: str,
        num_frames: int = 16,         # T timesteps per clip
        frame_size: int = 224,
        audio_sr: int = 16000,
        audio_chunk_sec: float = 1.0,
        lip_size: int = 96,
        transform=None,
    ):
        self.manifest = json.load(open(manifest_path))
        self.T = num_frames
        self.frame_size = frame_size
        self.audio_sr = audio_sr
        self.chunk_samples = int(audio_sr * audio_chunk_sec)
        self.lip_size = lip_size
        self.transform = transform

        # Separate pools for hard-negative mining
        self.real_videos = [s for s in self.manifest if not s.get("video_fake")]
        self.real_audios  = [s for s in self.manifest if not s.get("audio_fake")]
        self.fake_videos  = [s for s in self.manifest if s.get("video_fake")]
        self.synth_audios = [s for s in self.manifest if s.get("audio_fake")]

    # ------------------------------------------------------------------ #
    # Pseudo-multimodal sample factory
    # ------------------------------------------------------------------ #
    def build_sample(self, idx: int):
        """
        With equal probability return one of four cross-modal combos.
        This teaches the model *inconsistency* rather than single-modality fakes.
        """
        r = random.random()
        if r < 0.25:                                      # REAL
            entry = self.manifest[idx % len(self.real_videos)]
            vp, ap, label = entry["video"], entry.get("audio", entry["video"]), 0
        elif r < 0.50:                                    # deepfake video + real audio
            vp = random.choice(self.fake_videos)["video"]
            ap = random.choice(self.real_audios).get("audio", random.choice(self.real_audios)["video"])
            label = 1
        elif r < 0.75:                                    # real video + synth audio
            vp = random.choice(self.real_videos)["video"]
            ap = random.choice(self.synth_audios).get("audio", random.choice(self.synth_audios)["video"])
            label = 2
        else:                                             # deepfake video + synth audio
            vp = random.choice(self.fake_videos)["video"]
            ap = random.choice(self.synth_audios).get("audio", random.choice(self.synth_audios)["video"])
            label = 3
        return vp, ap, label

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        video_path, audio_path, label = self.build_sample(idx)

        frames   = self._load_video_frames(video_path)     # (T, C, H, W)
        audio    = self._load_audio_chunk(audio_path)      # (1, samples)
        lip_seq  = self._load_lip_sequence(video_path)     # (T, 1, 96, 96)

        return {
            "frames":   torch.tensor(frames,  dtype=torch.float32),
            "audio":    torch.tensor(audio,   dtype=torch.float32),
            "lip_seq":  torch.tensor(lip_seq, dtype=torch.float32),
            "label":    torch.tensor(label,   dtype=torch.long),
        }

    # ------------------------------------------------------------------ #
    # Loaders
    # ------------------------------------------------------------------ #
    def _load_video_frames(self, path: str) -> np.ndarray:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, total - 1, self.T, dtype=int)
        frames = []
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                frame = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8)
            frame = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                               (self.frame_size, self.frame_size))
            frames.append(frame)
        cap.release()
        arr = np.stack(frames).astype(np.float32) / 255.0    # (T, H, W, C)
        arr = arr.transpose(0, 3, 1, 2)                      # (T, C, H, W)
        return arr

    def _load_audio_chunk(self, path: str) -> np.ndarray:
        """Extract audio from file (video or wav), return fixed-length chunk."""
        try:
            data, sr = sf.read(path, always_2d=True)
            data = data[:, 0]                              # mono
            if sr != self.audio_sr:
                import resampy
                data = resampy.resample(data, sr, self.audio_sr)
        except Exception:
            data = np.zeros(self.chunk_samples, dtype=np.float32)

        # Pad or truncate to exact chunk size
        if len(data) >= self.chunk_samples:
            start = random.randint(0, len(data) - self.chunk_samples)
            data = data[start: start + self.chunk_samples]
        else:
            data = np.pad(data, (0, self.chunk_samples - len(data)))
        return data[np.newaxis].astype(np.float32)         # (1, samples)

    def _load_lip_sequence(self, path: str) -> np.ndarray:
        """
        Extract lip-region frames aligned to video frames.
        Falls back to center-crop if landmark detection fails.
        """
        from preprocessing.lip_extractor import extract_lip_sequence
        return extract_lip_sequence(path, self.T, self.lip_size)
