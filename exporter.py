"""
Stage 6 — ONNX Export Pipeline

Exports each component to a separate .onnx file for runtime efficiency:
  visual_encoder.onnx
  audio_encoder.onnx
  sync_encoder.onnx
  fusion_model.onnx

Also includes quantization (INT8) for edge/CPU deployment.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import logging
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

log = logging.getLogger(__name__)


# =========================================================
# Export helpers
# =========================================================

def _export(
    model: nn.Module,
    dummy_inputs: tuple,
    input_names: list,
    output_names: list,
    save_path: str,
    dynamic_axes: dict = None,
    opset: int = 17,
):
    model.eval()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_inputs,
        str(save_path),
        opset_version=opset,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes or {},
        do_constant_folding=True,
        export_params=True,
    )

    # Verify the exported model
    onnx_model = onnx.load(str(save_path))
    onnx.checker.check_model(onnx_model)
    log.info(f"✓ Exported & verified: {save_path}")
    return str(save_path)


def export_visual_encoder(encoder, save_path: str, T: int = 16, device="cpu"):
    """Export VisualEncoder. Dynamic batch + time axes."""
    encoder = encoder.to(device).eval()
    dummy = torch.randn(1, T, 3, 224, 224).to(device)
    return _export(
        encoder, (dummy,),
        input_names=["frames"],
        output_names=["visual_features"],
        save_path=save_path,
        dynamic_axes={
            "frames":           {0: "batch", 1: "time"},
            "visual_features":  {0: "batch", 1: "time"},
        },
    )


def export_audio_encoder(encoder, save_path: str, samples: int = 16000, device="cpu"):
    """Export AudioEncoder. Dynamic batch + sample axes."""
    encoder = encoder.to(device).eval()
    dummy = torch.randn(1, 1, samples).to(device)
    return _export(
        encoder, (dummy,),
        input_names=["audio_waveform"],
        output_names=["audio_features"],
        save_path=save_path,
        dynamic_axes={
            "audio_waveform": {0: "batch", 2: "samples"},
            "audio_features": {0: "batch", 1: "time"},
        },
    )


def export_sync_encoder(encoder, save_path: str, T: int = 16, device="cpu"):
    """Export SyncEncoder (3D-CNN). Dynamic batch + time axes."""
    encoder = encoder.to(device).eval()
    dummy = torch.randn(1, T, 1, 96, 96).to(device)
    return _export(
        encoder, (dummy,),
        input_names=["lip_frames"],
        output_names=["sync_features"],
        save_path=save_path,
        dynamic_axes={
            "lip_frames":    {0: "batch", 1: "time"},
            "sync_features": {0: "batch", 1: "time"},
        },
    )


class FusionONNXWrapper(nn.Module):
    """
    Wraps the fusion model accepting pre-computed encoder features
    instead of raw media — so the heavy encoders run once and can be
    swapped independently.

    Inputs:  vt (B,T,D), at (B,T,D), st (B,T,D)
    Outputs: logits (B,4), fake_prob (B,)
    """

    def __init__(self, fusion_model):
        super().__init__()
        self.fusion = fusion_model

    def forward(
        self,
        vt: torch.Tensor,
        at: torch.Tensor,
        st: torch.Tensor,
    ) -> tuple:
        # Bypass encoder calls — features are already extracted
        # Re-use fusion internals directly
        fm = self.fusion
        D, T = fm.D, vt.shape[1]

        vt = fm.v_proj(vt)
        at = fm.a_proj(at)
        st = fm.s_proj(st)

        vt = fm.v_temporal(vt)
        at = fm.a_temporal(at)
        st = fm.s_temporal(st)

        # Align
        import torch.nn.functional as F
        T_min = min(vt.shape[1], at.shape[1], st.shape[1])
        vt = F.interpolate(vt.transpose(1, 2), T_min).transpose(1, 2)
        at = F.interpolate(at.transpose(1, 2), T_min).transpose(1, 2)
        st = F.interpolate(st.transpose(1, 2), T_min).transpose(1, 2)

        at_x = fm.av_cross(at, vt)
        vt_x = fm.vs_cross(vt, st)
        st_x = fm.sa_cross(st, at)

        fused = torch.cat([vt_x, at_x, st_x], dim=-1)
        B = fused.shape[0]
        cls = fm.cls_token.expand(B, -1, -1)
        fused = torch.cat([cls, fused], dim=1)
        fused = fm.transformer(fused)
        cls_out = fused[:, 0]
        logits = fm.classifier(cls_out)
        fake_prob = 1 - torch.softmax(logits, dim=-1)[:, 0]
        return logits, fake_prob


def export_fusion_model(fusion_model, save_path: str, T: int = 16, D: int = 512, device="cpu"):
    """Export fusion model that takes pre-computed features."""
    wrapper = FusionONNXWrapper(fusion_model).to(device).eval()
    vt = torch.randn(1, T, D).to(device)
    at = torch.randn(1, T, D).to(device)
    st = torch.randn(1, T, D).to(device)
    return _export(
        wrapper, (vt, at, st),
        input_names=["visual_feat", "audio_feat", "sync_feat"],
        output_names=["logits", "fake_prob"],
        save_path=save_path,
        dynamic_axes={
            "visual_feat": {0: "batch", 1: "time"},
            "audio_feat":  {0: "batch", 1: "time"},
            "sync_feat":   {0: "batch", 1: "time"},
            "logits":      {0: "batch"},
            "fake_prob":   {0: "batch"},
        },
    )


# =========================================================
# INT8 Quantization for CPU/Edge deployment
# =========================================================

def quantize_model(onnx_path: str, suffix: str = "_int8") -> str:
    """
    Apply dynamic INT8 quantization.
    Reduces model size ~4x, faster on CPU with minimal accuracy loss.
    """
    out_path = onnx_path.replace(".onnx", f"{suffix}.onnx")
    quantize_dynamic(
        onnx_path,
        out_path,
        weight_type=QuantType.QInt8,
    )
    log.info(f"✓ Quantized INT8: {out_path}")
    return out_path


# =========================================================
# Full export pipeline
# =========================================================

def export_all(
    visual_enc,
    audio_enc,
    sync_enc,
    fusion_model,
    export_dir: str = "onnx_models",
    quantize: bool = True,
    device: str = "cpu",
):
    """Run complete export pipeline. Returns dict of paths."""
    out = {}
    ed = Path(export_dir)

    log.info("=== Exporting Visual Encoder ===")
    p = export_visual_encoder(visual_enc, str(ed / "visual_encoder.onnx"), device=device)
    out["visual"] = quantize_model(p) if quantize else p

    log.info("=== Exporting Audio Encoder ===")
    p = export_audio_encoder(audio_enc, str(ed / "audio_encoder.onnx"), device=device)
    out["audio"] = quantize_model(p) if quantize else p

    log.info("=== Exporting Sync Encoder ===")
    p = export_sync_encoder(sync_enc, str(ed / "sync_encoder.onnx"), device=device)
    out["sync"] = quantize_model(p) if quantize else p

    log.info("=== Exporting Fusion Model ===")
    p = export_fusion_model(fusion_model, str(ed / "fusion_model.onnx"), device=device)
    out["fusion"] = quantize_model(p) if quantize else p

    log.info(f"✓ All models exported to {export_dir}")
    return out


# =========================================================
# ONNX Runtime session factory
# =========================================================

def create_ort_sessions(onnx_paths: dict, use_gpu: bool = True) -> dict:
    """
    Creates optimized ORT InferenceSessions for all four models.
    Prefers CUDAExecutionProvider, falls back to CPU.
    """
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    log.info(f"ORT providers: {providers}")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 2
    opts.enable_mem_pattern = True

    sessions = {}
    for name, path in onnx_paths.items():
        sessions[name] = ort.InferenceSession(path, opts, providers=providers)
        log.info(f"✓ Session ready: {name} ({path})")
    return sessions
