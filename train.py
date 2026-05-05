"""
train.py — Master training script

Runs the full two-phase training pipeline:
  Phase 1: Pretrain each encoder independently
  Phase 2: Freeze encoders, train fusion model

Usage:
  python train.py --manifest data/manifest.json --ckpt_dir checkpoints/ --phase all
  python train.py --manifest data/manifest.json --ckpt_dir checkpoints/ --phase 1
  python train.py --manifest data/manifest.json --ckpt_dir checkpoints/ --phase 2
"""

import argparse
import torch
from torch.utils.data import DataLoader, random_split

from data.dataset_builder import PseudoMultimodalDataset
from encoders.models import VisualEncoder, AudioEncoder, SyncEncoder, load_encoders
from fusion.model import MultimodalFusionModel, DeepfakeDetectionLoss
from training.trainer import SingleModalityTrainer, FusionTrainer, make_weighted_sampler
from onnx_export.exporter import export_all


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest",    required=True,  help="Path to dataset manifest JSON")
    p.add_argument("--ckpt_dir",    default="checkpoints")
    p.add_argument("--export_dir",  default="onnx_models")
    p.add_argument("--phase",       default="all",  choices=["1", "2", "all", "export"])
    p.add_argument("--epochs_p1",   type=int, default=30)
    p.add_argument("--epochs_p2",   type=int, default=50)
    p.add_argument("--batch_size",  type=int, default=8)
    p.add_argument("--lr_p1",       type=float, default=3e-4)
    p.add_argument("--lr_p2",       type=float, default=1e-4)
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--quantize",    action="store_true", default=True)
    return p.parse_args()


def make_loaders(manifest, batch_size, num_workers):
    ds = PseudoMultimodalDataset(manifest)
    n_val = max(1, int(len(ds) * 0.15))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val])

    # Weighted sampler for class balance
    train_labels = [ds.manifest[i]["label"] for i in train_ds.indices]
    sampler = make_weighted_sampler(train_labels)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader


def run_phase1(args, train_loader, val_loader):
    print("\n" + "="*60)
    print("PHASE 1 — Encoder Pretraining")
    print("="*60)

    configs = [
        ("visual", VisualEncoder(pretrained=True)),
        ("audio",  AudioEncoder(pretrained=True)),
        ("sync",   SyncEncoder()),
    ]
    for name, encoder in configs:
        print(f"\n--- Training {name} encoder ---")
        trainer = SingleModalityTrainer(
            encoder=encoder,
            modality=name,
            save_dir=args.ckpt_dir,
            lr=args.lr_p1,
            device=args.device,
        )
        best_acc = trainer.fit(train_loader, val_loader, epochs=args.epochs_p1)
        print(f"  Best val accuracy ({name}): {best_acc:.4f}")


def run_phase2(args, train_loader, val_loader):
    print("\n" + "="*60)
    print("PHASE 2 — Fusion Training (encoders frozen)")
    print("="*60)

    visual, audio, sync = load_encoders(args.ckpt_dir, device=args.device)

    model = MultimodalFusionModel(
        visual_enc=visual,
        audio_enc=audio,
        sync_enc=sync,
        n_classes=4,
    )
    loss_fn = DeepfakeDetectionLoss(lambda1=0.3, lambda2=0.2)

    trainer = FusionTrainer(
        model=model,
        loss_fn=loss_fn,
        save_dir=args.ckpt_dir,
        lr=args.lr_p2,
        device=args.device,
        neg_ratio=0.4,
    )
    best_auroc = trainer.fit(train_loader, val_loader, epochs=args.epochs_p2)
    print(f"\n  Best val AUROC: {best_auroc:.4f}")
    return model, visual, audio, sync


def run_export(args, visual, audio, sync, fusion):
    print("\n" + "="*60)
    print("ONNX EXPORT")
    print("="*60)
    paths = export_all(
        visual_enc=visual,
        audio_enc=audio,
        sync_enc=sync,
        fusion_model=fusion,
        export_dir=args.export_dir,
        quantize=args.quantize,
        device="cpu",
    )
    print("\nExported ONNX models:")
    for k, v in paths.items():
        print(f"  {k:12s} → {v}")
    return paths


def main():
    args = parse_args()
    print(f"Device: {args.device}")

    train_loader, val_loader = make_loaders(args.manifest, args.batch_size, args.num_workers)

    if args.phase in ("1", "all"):
        run_phase1(args, train_loader, val_loader)

    if args.phase in ("2", "all", "export"):
        visual, audio, sync = load_encoders(args.ckpt_dir, device=args.device)
        fusion = MultimodalFusionModel(visual, audio, sync, n_classes=4)

        if args.phase in ("2", "all"):
            loss_fn = DeepfakeDetectionLoss()
            trainer = FusionTrainer(
                model=fusion, loss_fn=loss_fn,
                save_dir=args.ckpt_dir,
                lr=args.lr_p2, device=args.device,
            )
            trainer.fit(train_loader, val_loader, epochs=args.epochs_p2)

        # Load best weights before export
        import torch
        fusion.load_state_dict(
            torch.load(f"{args.ckpt_dir}/fusion_model.pt", map_location="cpu")
        )
        run_export(args, visual, audio, sync, fusion)


if __name__ == "__main__":
    main()
