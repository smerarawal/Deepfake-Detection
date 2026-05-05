"""
Stage 2 — Feature Extraction Encoders

Three independent encoders pre-trained separately (Phase 1):
  VisualEncoder  → vt ∈ R^1792   (EfficientNet-B4 backbone)
  AudioEncoder   → at ∈ R^768    (Wav2Vec 2.0 features)
  SyncEncoder    → st ∈ R^512    (3D-CNN on lip frames)

Each can be exported to ONNX independently.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


# =========================================================
# 1. VISUAL ENCODER
# =========================================================
class VisualEncoder(nn.Module):
    """
    EfficientNet-B4 backbone → temporal pooling → projection.
    Input:  (B, T, C, H, W)  — T frames per clip
    Output: (B, T, d_v)       — d_v = 512 projected
    """

    D_OUT = 512

    def __init__(self, pretrained: bool = True, freeze_bn: bool = True):
        super().__init__()
        from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights
        w = EfficientNet_B4_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b4(weights=w)

        # Remove classification head; keep feature extractor (1792-d)
        self.features = backbone.features
        self.pool = backbone.avgpool          # AdaptiveAvgPool2d(1)
        self.raw_dim = 1792

        self.proj = nn.Sequential(
            nn.Linear(self.raw_dim, self.D_OUT),
            nn.LayerNorm(self.D_OUT),
            nn.GELU(),
        )

        if freeze_bn:
            for m in self.features.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 3, 224, 224)"""
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        feats = self.features(x)              # (B*T, 1792, h, w)
        feats = self.pool(feats).flatten(1)   # (B*T, 1792)
        feats = self.proj(feats)              # (B*T, D_OUT)
        return feats.reshape(B, T, self.D_OUT)


# =========================================================
# 2. AUDIO ENCODER
# =========================================================
class AudioEncoder(nn.Module):
    """
    Wav2Vec 2.0 (base) feature extractor → projection to d_a = 512.
    Input:  (B, 1, samples)   — raw 16kHz mono waveform
    Output: (B, T_audio, d_a)
    """

    D_OUT = 512

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from transformers import Wav2Vec2Model, Wav2Vec2Config

        if pretrained:
            self.wav2vec = Wav2Vec2Model.from_pretrained(
                "facebook/wav2vec2-base",
                output_hidden_states=False,
            )
        else:
            cfg = Wav2Vec2Config()
            self.wav2vec = Wav2Vec2Model(cfg)

        self.wav2vec_dim = 768        # wav2vec2-base hidden size
        self.proj = nn.Sequential(
            nn.Linear(self.wav2vec_dim, self.D_OUT),
            nn.LayerNorm(self.D_OUT),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, samples)"""
        x = x.squeeze(1)                       # (B, samples)
        out = self.wav2vec(x).last_hidden_state  # (B, T_a, 768)
        return self.proj(out)                   # (B, T_a, D_OUT)


# =========================================================
# 3. SYNC ENCODER  (Lip Audio Sync)
# =========================================================
class SyncEncoder(nn.Module):
    """
    3D-CNN on lip-region frames → temporal embedding.
    Captures subtle mouth movements for audio-visual sync detection.

    Input:  (B, T, 1, 96, 96)  — grayscale lip crops
    Output: (B, T, d_s)         — d_s = 512
    """

    D_OUT = 512

    def __init__(self):
        super().__init__()
        # 3D conv stack: (B, C, T, H, W)
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),

            nn.Conv3d(32, 64, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),

            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
        )

        self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))  # keep T, pool H,W

        self.proj = nn.Sequential(
            nn.Linear(256, self.D_OUT),
            nn.LayerNorm(self.D_OUT),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 1, 96, 96)"""
        B, T, C, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4)              # (B, 1, T, H, W)
        x = self.conv3d(x)                         # (B, 256, T', H', W')
        x = self.spatial_pool(x)                   # (B, 256, T', 1, 1)
        x = x.squeeze(-1).squeeze(-1)              # (B, 256, T')
        x = x.permute(0, 2, 1)                     # (B, T', 256)
        return self.proj(x)                        # (B, T', D_OUT)


# =========================================================
# Factory: load all three from checkpoint
# =========================================================
def load_encoders(ckpt_dir: str, device: str = "cuda") -> Tuple:
    visual = VisualEncoder(pretrained=False)
    audio  = AudioEncoder(pretrained=False)
    sync   = SyncEncoder()

    def _load(model, name):
        path = f"{ckpt_dir}/{name}.pt"
        if __import__("os").path.exists(path):
            model.load_state_dict(torch.load(path, map_location=device))
        return model.to(device)

    return _load(visual, "visual_encoder"), \
           _load(audio,  "audio_encoder"),  \
           _load(sync,   "sync_encoder")
