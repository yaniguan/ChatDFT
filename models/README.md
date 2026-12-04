# ChatDFT 2.0 — Trained Model Zoo & Hoffman2 GPU Benchmarks

All checkpoints in this directory were trained on **UCLA Hoffman2** across two iterative waves:
- **Wave 1**: `NVIDIA L40S` (48 GB VRAM, CUDA 12.8, PyTorch 2.11) — [`logs/wave1_l40s_48gb_train.log`](logs/wave1_l40s_48gb_train.log)
- **Wave 2**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (98 GB GDDR7 VRAM, CUDA 12.8, PyTorch 2.11) — [`logs/wave2_blackwell_98gb_train.log`](logs/wave2_blackwell_98gb_train.log)

![Hoffman2 GPU Benchmarks](../docs/figures/hoffman2_gpu_benchmarks.png)

## Included Checkpoints & Release Weights

| Model Family | Checkpoint Path | Size | Wave 2 Test Metric |
|---|---|---:|---|
| **5-Seed `SE(3)-Transformer` Ensemble** | `gnn_surrogates/se3_ensemble_0..4.pt` | `5 × 755 KB` | **`MAE = 0.0620 eV`**, **$R^2 = 0.9918$** (6,000 pure + bimetallic slabs) |
| **6 Surface Adsorption GNNs** | `gnn_surrogates/{gat,dimenet,se3_transformer,mpnn,schnet,mlp}.pt` | `24–755 KB` | `GAT` **`MAE = 0.0614 eV`** ($R^2 = 0.9932$), `DimeNet` `0.0656 eV` |
| **Trimodal InfoNCE `TrainableGrounder` v2** | `hypothesis_grounder/hypothesis_grounder.pt` | `468 KB` | **`ROC-AUC = 0.9688`** across CO2RR, HER, OER, NRR, ORR |
| **`SCFTrajectoryNet` v2 (1D-Conv + BiGRU + FFT)** | `scf_predictor/scf_predictor.pt` | `398 KB` | **`98.56%` 5-way acc**, **`100%` sloshing acc**, **`1.421` step MAE** |
| **`SurfaceChargingNet` (GC-DFT VASPsol)** | `sc_surrogate/sc_surrogate.pt` | `278 KB` | **$U_{\mathrm{PZC}}$ `MAE = 23.1 mV`** ($R^2 = 0.9969$), $C_{\mathrm{diff}}$ `MAE = 0.394 μF/cm²` |
| **`Qwen2.5-7B-Instruct` LoRA (`r=32, α=64`)** | `intent_lora/qwen25_7b_intent_adapter/` + [GitHub Release `v2.0.0`](https://github.com/yaniguan/ChatDFT/releases/tag/v2.0.0) | `141 MB` (BF16 Release) | **`100.00%` field accuracy**, **`100.00%` critical EM (`30/30`)** |

### Downloading Full `Qwen2.5-7B` LoRA Weights (`adapter_model.safetensors`)

All PyTorch science checkpoints (`.pt`) are committed directly in this folder. Because the `r=32` `Qwen2.5-7B-Instruct` LoRA adapter exceeds GitHub's single-file git limit, its lossless `bfloat16` weights bundle (`qwen25_7b_chatdft_lora_r32_bf16.tar.gz`) is published on [**GitHub Releases (`v2.0.0`)**](https://github.com/yaniguan/ChatDFT/releases/tag/v2.0.0):

```bash
curl -L https://github.com/yaniguan/ChatDFT/releases/download/v2.0.0/qwen25_7b_chatdft_lora_r32_bf16.tar.gz \
  | tar -xz -C models/intent_lora/
```
