"""
Stage 4/5 — Multimodal Transformer Fusion + Loss Functions

Architecture:
  X = [vt, at, st]  concatenated along feature dim
  → Temporal Transformer (BiLSTM branch for motion patterns)
  → Cross-modal attention
  → MLP classifier

Loss:
  L = L_cls + λ1 * L_sync + λ2 * L_contrast
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from encoders.models import VisualEncoder, AudioEncoder, SyncEncoder


# =========================================================
# Temporal Modeling — BiLSTM over encoder outputs
# =========================================================
class TemporalModule(nn.Module):
    """
    Processes per-timestep encoder outputs with a BiLSTM to capture
    unnatural motion patterns over time.
    Input:  (B, T, d)
    Output: (B, T, d)   — same dimension, temporally contextualized
    """

    def __init__(self, d: int = 512, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d,
            hidden_size=d // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)     # (B, T, d) — bi-dir halves then concat
        return self.norm(out + x) # residual


# =========================================================
# Cross-Modal Attention
# =========================================================
class CrossModalAttention(nn.Module):
    """
    Query from modality A, Keys/Values from modality B.
    Forces the model to look for inconsistencies between streams.
    """

    def __init__(self, d: int = 512, n_heads: int = 8):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """query, context: (B, T, d)"""
        attended, _ = self.attn(query, context, context)
        return self.norm(attended + query)


# =========================================================
# Full Fusion Model
# =========================================================
class MultimodalFusionModel(nn.Module):
    """
    Phase 2 model — encoders are FROZEN, only this fusion is trained.

    Inputs (per forward call):
      frames:   (B, T, 3, 224, 224)
      audio:    (B, 1, samples)
      lip_seq:  (B, T, 1, 96, 96)

    Output:
      logits:   (B, 4)   — 4-class: real / 3 fake types
      feats:    dict      — intermediate features for loss computation
    """

    D = 512      # unified feature dimension

    def __init__(
        self,
        visual_enc: VisualEncoder,
        audio_enc:  AudioEncoder,
        sync_enc:   SyncEncoder,
        n_classes:  int = 4,
        n_heads:    int = 8,
        n_tf_layers: int = 4,
        dropout:    float = 0.1,
    ):
        super().__init__()

        # Frozen encoders
        self.visual_enc = visual_enc
        self.audio_enc  = audio_enc
        self.sync_enc   = sync_enc
        for enc in [visual_enc, audio_enc, sync_enc]:
            for p in enc.parameters():
                p.requires_grad = False

        # Projection to unified D
        self.v_proj = nn.Linear(visual_enc.D_OUT, self.D)
        self.a_proj = nn.Linear(audio_enc.D_OUT,  self.D)
        self.s_proj = nn.Linear(sync_enc.D_OUT,   self.D)

        # Temporal modeling per modality
        self.v_temporal = TemporalModule(self.D)
        self.a_temporal = TemporalModule(self.D)
        self.s_temporal = TemporalModule(self.D)

        # Cross-modal attention (audio attends to lip sync, video attends to audio)
        self.av_cross = CrossModalAttention(self.D, n_heads)   # audio ← video
        self.vs_cross = CrossModalAttention(self.D, n_heads)   # video ← sync
        self.sa_cross = CrossModalAttention(self.D, n_heads)   # sync  ← audio

        # Multimodal transformer fusion
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.D * 3,
            nhead=n_heads,
            dim_feedforward=self.D * 8,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_tf_layers)

        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.D * 3))

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(self.D * 3, self.D),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.D, n_classes),
        )

        # Sync projection for L_sync loss (audio↔lip alignment)
        self.sync_proj_a = nn.Linear(self.D, 128)
        self.sync_proj_s = nn.Linear(self.D, 128)

    # ---------------------------------------------------------------- #

    def forward(self, frames, audio, lip_seq):
        # --- Encode ---
        with torch.no_grad():
            vt = self.visual_enc(frames)      # (B, T, D_v)
            at = self.audio_enc(audio)        # (B, T_a, D_a)
            st = self.sync_enc(lip_seq)       # (B, T_s, D_s)

        # --- Project to unified D ---
        vt = self.v_proj(vt)                  # (B, T, D)
        at = self.a_proj(at)                  # (B, T_a, D)
        st = self.s_proj(st)                  # (B, T_s, D)

        # --- Temporal modeling ---
        vt = self.v_temporal(vt)
        at = self.a_temporal(at)
        st = self.s_temporal(st)

        # Align sequence lengths (interpolate to min T)
        T_min = min(vt.shape[1], at.shape[1], st.shape[1])
        vt = F.interpolate(vt.transpose(1, 2), T_min).transpose(1, 2)
        at = F.interpolate(at.transpose(1, 2), T_min).transpose(1, 2)
        st = F.interpolate(st.transpose(1, 2), T_min).transpose(1, 2)

        # --- Cross-modal attention ---
        at_x = self.av_cross(at, vt)
        vt_x = self.vs_cross(vt, st)
        st_x = self.sa_cross(st, at)

        # --- Concatenate and fuse ---
        fused = torch.cat([vt_x, at_x, st_x], dim=-1)   # (B, T, 3D)

        # Prepend CLS token
        B = fused.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        fused = torch.cat([cls, fused], dim=1)            # (B, T+1, 3D)

        fused = self.transformer(fused)                   # (B, T+1, 3D)
        cls_out = fused[:, 0]                             # (B, 3D)

        logits = self.classifier(cls_out)                 # (B, n_classes)

        # Sync features for L_sync loss
        sync_a = self.sync_proj_a(at_x)   # (B, T, 128)
        sync_s = self.sync_proj_s(st_x)   # (B, T, 128)

        return logits, {
            "vt": vt_x, "at": at_x, "st": st_x,
            "sync_a": sync_a, "sync_s": sync_s,
            "cls_feat": cls_out,
        }


# =========================================================
# Loss Functions
# =========================================================
class DeepfakeDetectionLoss(nn.Module):
    """
    L = L_cls + λ1 * L_sync + λ2 * L_contrast
    """

    def __init__(self, lambda1: float = 0.3, lambda2: float = 0.2, margin: float = 1.0):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.margin  = margin
        self.ce      = nn.CrossEntropyLoss(label_smoothing=0.05)

    def forward(self, logits, feats, labels):
        # 1. Classification loss
        L_cls = self.ce(logits, labels)

        # 2. Sync loss — encourage audio and lip features to align for real samples
        sync_a = F.normalize(feats["sync_a"], dim=-1)   # (B, T, 128)
        sync_s = F.normalize(feats["sync_s"], dim=-1)
        sync_sim = (sync_a * sync_s).sum(-1).mean(-1)   # (B,)

        real_mask = (labels == 0).float()
        # Real: maximize similarity (loss = 1 - sim); fake: don't constrain
        L_sync = (real_mask * (1 - sync_sim)).mean()

        # 3. Contrastive loss — push apart cross-modal mismatches
        # Use cls features: real vs hard-negative pairs
        cls_feat = F.normalize(feats["cls_feat"], dim=-1)   # (B, 3D)
        # Pairwise cosine similarity within batch
        sim_matrix = cls_feat @ cls_feat.T                  # (B, B)

        # Hard-negative: real–fake pairs should have low similarity
        label_matrix = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        # Contrastive: maximize intra-class similarity, minimize inter-class
        pos_pairs = sim_matrix * label_matrix
        neg_pairs = sim_matrix * (1 - label_matrix)
        L_contrast = torch.clamp(self.margin - pos_pairs + neg_pairs, min=0).mean()

        total = L_cls + self.lambda1 * L_sync + self.lambda2 * L_contrast
        return total, {
            "L_cls": L_cls.item(),
            "L_sync": L_sync.item(),
            "L_contrast": L_contrast.item(),
            "total": total.item(),
        }
