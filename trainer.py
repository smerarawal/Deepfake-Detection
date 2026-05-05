"""
Stage 3/4 — Two-Phase Training Strategy

Phase 1: Train each encoder independently (real vs fake, single modality)
Phase 2: Freeze encoders, train fusion model with full multimodal loss
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# =========================================================
# PHASE 1 — Single-modality pretraining
# =========================================================

class SingleModalityTrainer:
    """
    Trains a single encoder + lightweight head for binary real/fake detection.
    Used in Phase 1 for visual, audio, and sync encoders independently.
    """

    def __init__(
        self,
        encoder: nn.Module,
        modality: str,            # "visual" | "audio" | "sync"
        save_dir: str = "checkpoints",
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        device: str = "cuda",
    ):
        self.encoder = encoder.to(device)
        self.modality = modality
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

        # Lightweight binary head
        d_out = encoder.D_OUT
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),   # pool over time
            nn.Flatten(),
            nn.Linear(d_out, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),         # binary: real=0, fake=1
        ).to(device)

        self.opt = AdamW(
            list(encoder.parameters()) + list(self.head.parameters()),
            lr=lr, weight_decay=weight_decay,
        )
        self.scheduler = CosineAnnealingWarmRestarts(self.opt, T_0=10, T_mult=2)
        self.scaler = GradScaler()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    def _extract(self, batch):
        """Route batch to correct modality input."""
        if self.modality == "visual":
            x = batch["frames"].to(self.device)
            return self.encoder(x)                 # (B, T, D)
        elif self.modality == "audio":
            x = batch["audio"].to(self.device)
            return self.encoder(x)                 # (B, T_a, D)
        elif self.modality == "sync":
            x = batch["lip_seq"].to(self.device)
            return self.encoder(x)                 # (B, T_s, D)

    def train_epoch(self, loader: DataLoader) -> dict:
        self.encoder.train()
        self.head.train()
        total_loss, correct, total = 0.0, 0, 0

        for batch in loader:
            # Binary label: 0=real, 1=any-fake
            labels = (batch["label"] > 0).long().to(self.device)

            self.opt.zero_grad()
            with autocast():
                feats = self._extract(batch)        # (B, T, D)
                # Pool over T for classification
                logits = self.head(feats.transpose(1, 2))  # head expects (B, D, T)
                loss = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.head.parameters()), 1.0
            )
            self.scaler.step(self.opt)
            self.scaler.update()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        self.scheduler.step()
        return {"loss": total_loss / total, "acc": correct / total}

    @torch.no_grad()
    def eval_epoch(self, loader: DataLoader) -> dict:
        self.encoder.eval()
        self.head.eval()
        total_loss, correct, total = 0.0, 0, 0

        for batch in loader:
            labels = (batch["label"] > 0).long().to(self.device)
            with autocast():
                feats = self._extract(batch)
                logits = self.head(feats.transpose(1, 2))
                loss = self.criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        return {"loss": total_loss / total, "acc": correct / total}

    def fit(self, train_loader, val_loader, epochs=30):
        best_val_acc = 0.0
        for epoch in range(epochs):
            tr = self.train_epoch(train_loader)
            vl = self.eval_epoch(val_loader)
            log.info(
                f"[{self.modality}] Epoch {epoch+1}/{epochs} | "
                f"train_loss={tr['loss']:.4f} train_acc={tr['acc']:.4f} | "
                f"val_loss={vl['loss']:.4f} val_acc={vl['acc']:.4f}"
            )
            if vl["acc"] > best_val_acc:
                best_val_acc = vl["acc"]
                path = self.save_dir / f"{self.modality}_encoder.pt"
                torch.save(self.encoder.state_dict(), path)
                log.info(f"  ✓ Saved best {self.modality} encoder → {path}")
        return best_val_acc


# =========================================================
# PHASE 2 — Fusion training with hard negatives
# =========================================================

class HardNegativeSampler:
    """
    Generates hard-negative pairs within a batch:
      - Correct video + wrong audio
      - Correct audio + wrong lips
    Forces the fusion model to detect cross-modal inconsistency.
    """

    def __init__(self, neg_ratio: float = 0.4):
        self.neg_ratio = neg_ratio   # fraction of batch to corrupt

    def corrupt_batch(self, batch: dict) -> dict:
        """
        Returns a new batch where neg_ratio of samples have
        shuffled audio or lip sequences, all labelled as FAKE.
        """
        B = batch["frames"].shape[0]
        n_corrupt = max(1, int(B * self.neg_ratio))
        indices = torch.randperm(B)[:n_corrupt]

        new_batch = {k: v.clone() for k, v in batch.items()}

        for idx in indices:
            # Randomly choose corruption type
            r = torch.rand(1).item()
            # Pick a different sample index for the swap
            swap_idx = (idx + torch.randint(1, B, (1,)).item()) % B

            if r < 0.5:
                # Wrong audio → fake (label=1)
                new_batch["audio"][idx] = batch["audio"][swap_idx]
            else:
                # Wrong lip sequence → fake (label=2)
                new_batch["lip_seq"][idx] = batch["lip_seq"][swap_idx]

            new_batch["label"][idx] = torch.tensor(
                1 if r < 0.5 else 2, dtype=torch.long
            )

        return new_batch


class FusionTrainer:
    """
    Phase 2: trains only the fusion model with frozen encoders.
    Applies hard negative sampling and the full composite loss.
    """

    def __init__(
        self,
        model,                        # MultimodalFusionModel
        loss_fn,                      # DeepfakeDetectionLoss
        save_dir: str = "checkpoints",
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        device: str = "cuda",
        neg_ratio: float = 0.4,
    ):
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.sampler = HardNegativeSampler(neg_ratio)

        # Only optimize fusion parameters (encoders are frozen)
        fusion_params = [p for p in model.parameters() if p.requires_grad]
        log.info(f"Fusion trainable params: {sum(p.numel() for p in fusion_params):,}")

        self.opt = AdamW(fusion_params, lr=lr, weight_decay=weight_decay)
        self.scheduler = CosineAnnealingWarmRestarts(self.opt, T_0=15, T_mult=2)
        self.scaler = GradScaler()

    def train_epoch(self, loader: DataLoader) -> dict:
        self.model.train()
        stats = {"total": 0.0, "L_cls": 0.0, "L_sync": 0.0, "L_contrast": 0.0}
        correct, total = 0, 0

        for batch in loader:
            # Apply hard negative corruption
            batch = self.sampler.corrupt_batch(batch)

            frames  = batch["frames"].to(self.device)
            audio   = batch["audio"].to(self.device)
            lip_seq = batch["lip_seq"].to(self.device)
            labels  = batch["label"].to(self.device)

            self.opt.zero_grad()
            with autocast():
                logits, feats = self.model(frames, audio, lip_seq)
                loss, loss_dict = self.loss_fn(logits, feats, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], 1.0
            )
            self.scaler.step(self.opt)
            self.scaler.update()

            B = labels.size(0)
            for k in stats:
                stats[k] += loss_dict.get(k, loss_dict.get("total", 0)) * B
            correct += (logits.argmax(1) == labels).sum().item()
            total += B

        self.scheduler.step()
        return {k: v / total for k, v in stats.items()} | {"acc": correct / total}

    @torch.no_grad()
    def eval_epoch(self, loader: DataLoader) -> dict:
        self.model.eval()
        correct, total = 0, 0
        all_probs, all_labels = [], []

        for batch in loader:
            frames  = batch["frames"].to(self.device)
            audio   = batch["audio"].to(self.device)
            lip_seq = batch["lip_seq"].to(self.device)
            labels  = batch["label"].to(self.device)

            with autocast():
                logits, _ = self.model(frames, audio, lip_seq)

            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        all_probs  = torch.cat(all_probs)
        all_labels = torch.cat(all_labels)
        fake_score = 1 - all_probs[:, 0]   # P(any fake)

        # Binary AUROC (real=0 vs fake=1+2+3)
        from sklearn.metrics import roc_auc_score
        binary_labels = (all_labels > 0).numpy()
        auroc = roc_auc_score(binary_labels, fake_score.numpy())

        return {"acc": correct / total, "auroc": auroc}

    def fit(self, train_loader, val_loader, epochs=50):
        best_auroc = 0.0
        for epoch in range(epochs):
            tr = self.train_epoch(train_loader)
            vl = self.eval_epoch(val_loader)
            log.info(
                f"[Fusion] Epoch {epoch+1}/{epochs} | "
                f"L={tr['total']:.4f} cls={tr['L_cls']:.4f} "
                f"sync={tr['L_sync']:.4f} contrast={tr['L_contrast']:.4f} | "
                f"val_acc={vl['acc']:.4f} auroc={vl['auroc']:.4f}"
            )
            if vl["auroc"] > best_auroc:
                best_auroc = vl["auroc"]
                path = self.save_dir / "fusion_model.pt"
                torch.save(self.model.state_dict(), path)
                log.info(f"  ✓ Saved best fusion model (AUROC={best_auroc:.4f}) → {path}")
        return best_auroc


# =========================================================
# Weighted sampler for class imbalance
# =========================================================
def make_weighted_sampler(labels: list) -> WeightedRandomSampler:
    """Handles class imbalance — real samples are often underrepresented."""
    counts = np.bincount(labels)
    weights = 1.0 / counts[labels]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(labels),
        replacement=True,
    )
