# Multimodal Deepfake Detection System

Real-time deepfake detection operating at the **network layer** during live video calls. Detects cross-modal inconsistencies across video, audio, and lip-sync using three frozen encoders fused by a Transformer.

---

## Architecture Overview

```
Video Call Stream
      │
      ▼
┌─────────────────────────────────────────────┐
│              PREPROCESSING                   │
│  Video frames   Audio chunks   Lip crops     │
│  MTCNN→224×224  16kHz mono     MediaPipe     │
│                 1s windows     →96×96 gray   │
└──────────────────────────────────────────────┘
      │           │              │
      ▼           ▼              ▼
┌──────────┐ ┌──────────┐ ┌──────────────┐
│ Visual   │ │ Audio    │ │ Sync         │
│ Encoder  │ │ Encoder  │ │ Encoder      │
│ EffNet-B4│ │ Wav2Vec2 │ │ 3D-CNN       │
│ →R^512   │ │ →R^512   │ │ →R^512       │
└──────────┘ └──────────┘ └──────────────┘
        ▼           ▼           ▼
        [Temporal BiLSTM per modality]
        ▼           ▼           ▼
        [Cross-Modal Attention]
              ▼
    [Multimodal Transformer Fusion]
    L = L_cls + λ1·L_sync + λ2·L_contrast
              ▼
    P(fake) + modality flags
              ▼
    Network Layer Output / Alert
```

---

## Quickstart

### 1. Install

```bash
pip install -r requirements.txt

# For network capture (Linux/Mac only):
sudo apt install tshark   # or: brew install wireshark
```

### 2. Prepare Dataset Manifest

Create `data/manifest.json`:
```json
[
  {"video": "ff++/real/video001.mp4", "label": 0, "video_fake": false, "audio_fake": false},
  {"video": "ff++/fake/video001.mp4", "label": 1, "video_fake": true,  "audio_fake": false},
  {"video": "real.mp4", "audio": "asvspoof/fake001.wav", "label": 2, "video_fake": false, "audio_fake": true}
]
```

**Dataset sources:**
- Video (real/deepfake): [FaceForensics++](https://github.com/ondyari/FaceForensics), [DFDC](https://ai.meta.com/datasets/dfdc/)
- Audio (real/synthetic): [ASVspoof 2019/2021](https://www.asvspoof.org/)

### 3. Train — Phase 1 (encoder pretraining)

```bash
python train.py \
  --manifest data/manifest.json \
  --ckpt_dir checkpoints/ \
  --phase 1 \
  --epochs_p1 30 \
  --batch_size 16
```

### 4. Train — Phase 2 (fusion, frozen encoders)

```bash
python train.py \
  --manifest data/manifest.json \
  --ckpt_dir checkpoints/ \
  --phase 2 \
  --epochs_p2 50 \
  --batch_size 8
```

### 5. Export to ONNX

```bash
python train.py \
  --manifest data/manifest.json \
  --ckpt_dir checkpoints/ \
  --phase export \
  --export_dir onnx_models/ \
  --quantize   # optional INT8 quantization
```

This produces:
```
onnx_models/
  visual_encoder_int8.onnx
  audio_encoder_int8.onnx
  sync_encoder_int8.onnx
  fusion_model_int8.onnx
```

---

## Running Detection

### Network layer (live video call interception)

```bash
# Requires root/sudo for packet capture
sudo python run.py --mode network --iface eth0 --onnx_dir onnx_models/
```

### Webcam + microphone demo

```bash
python run.py --mode webcam --onnx_dir onnx_models/
```

### Analyse a recorded file

```bash
python run.py \
  --mode file \
  --input recording.mp4 \
  --output results.json \
  --onnx_dir onnx_models/
```

---

## Training Strategy Details

### Phase 1 — Single-modality pretraining

Each encoder is trained independently on binary real/fake classification before fusion:

| Encoder       | Input             | Output dim | Backbone       |
|---------------|-------------------|------------|----------------|
| VisualEncoder | (B,T,3,224,224)  | 512        | EfficientNet-B4|
| AudioEncoder  | (B,1,16000)      | 512        | Wav2Vec 2.0    |
| SyncEncoder   | (B,T,1,96,96)    | 512        | 3D-CNN         |

### Phase 2 — Fusion with hard negatives

Encoders are **frozen**. Only the fusion model trains.

**Hard negative sampling (40% of batch):**
- Correct video + swapped audio → label=FAKE
- Correct audio + swapped lip sequence → label=FAKE

Forces model to detect **cross-modal inconsistency**, not just per-modality artifacts.

### Loss function

```
L = L_cls + 0.3 * L_sync + 0.2 * L_contrast

L_cls      = CrossEntropy(4-class)        — what type of fake?
L_sync     = mean(1 - cosine_sim(at, st)) — audio/lip alignment
L_contrast = max(0, margin - sim_same + sim_diff) — push fakes apart
```

### Pseudo-multimodal samples

To teach cross-modal mismatch detection, samples are constructed as:

| Combination                          | Label |
|--------------------------------------|-------|
| Real video + real audio              | 0     |
| Deepfake video + real audio          | 1     |
| Real video + synthetic audio         | 2     |
| Deepfake video + synthetic audio     | 3     |

---

## Real-Time Network Layer

The detector hooks into live calls at the packet level:

```
Network packets (UDP/RTP)
  → pyshark LiveCapture
  → RTP demux (H.264 video / Opus audio)
  → SlidingWindowBuffer (1.6s clips, 0.5s stride → 2Hz detection)
  → asyncio inference queue
  → ONNX pipeline (4 models in sequence)
  → DetectionResult(fake_prob, label, modality_flags, latency_ms)
```

**Typical latency:** ~80–150ms per clip on GPU, ~250–400ms on CPU (INT8)

---

## Project Structure

```
deepfake_detector/
├── data/
│   └── dataset_builder.py      # PseudoMultimodalDataset
├── preprocessing/
│   └── lip_extractor.py        # MediaPipe lip extraction + temporal alignment
├── encoders/
│   └── models.py               # VisualEncoder, AudioEncoder, SyncEncoder
├── fusion/
│   └── model.py                # MultimodalFusionModel + DeepfakeDetectionLoss
├── training/
│   └── trainer.py              # Phase1/Phase2 trainers + hard negative sampler
├── onnx_export/
│   └── exporter.py             # ONNX export + INT8 quantization + ORT sessions
├── realtime/
│   └── detector.py             # RTP capture + sliding buffer + async inference
├── train.py                    # Master training CLI
├── run.py                      # Detection CLI (network/webcam/file)
└── requirements.txt
```

---

## Performance Targets

| Metric                  | Target       |
|-------------------------|--------------|
| AUROC (binary real/fake)| > 0.92       |
| F1 (fake classes 1–3)   | > 0.88       |
| False positive rate     | < 5%         |
| Inference latency (GPU) | < 150ms/clip |
| Inference latency (CPU) | < 400ms/clip |
| Model size (INT8)       | < 50MB total |
