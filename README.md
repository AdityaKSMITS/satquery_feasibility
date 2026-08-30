# SatQuery AI — Rapid Feasibility Study (DGX Spark)

Feasibility validation pipeline for the SIH 2026 **"SatQuery AI"** problem.
NOT a final project build — a 4–8 hour experiment to decide GO / NO-GO.

> [!IMPORTANT]
> **Dataset lock:** BigEarthNet, VRSBench, RSVQA, CDVQA only. No external data.

## Validated Capabilities

| # | Capability | Script |
|---|------------|--------|
| 1 | RS vision-language adaptation | `scripts/preprocess_bigearthnet.py` |
| 2 | Single-image VQA (RSVQA) | `scripts/train_vqa.py --dataset rsvqa` |
| 3 | Captioning (VRSBench) | `scripts/train_vqa.py --dataset vrsbench --task captioning` |
| 4 | Bi-temporal change VQA (CDVQA) | `scripts/train_vqa.py --dataset cdvqa` |
| 5 | Optical-SAR fusion | `scripts/optical_sar_poc.py` |
| 6 | Agentic query routing | `scripts/agent_router.py` |

## Structure

```
satquery_feasibility/
├── docs/          # playbook.md (full feasibility playbook), DATA_PULL.md (dataset download guide)
├── data/          # bigearthnet, vrsbench, rsvqa, cdvqa (download only — locked)
├── models/
├── configs/
├── scripts/
│   ├── datasets/        # rsvqa, cdvqa, vrsbench dataset classes
│   ├── verify_datasets.py
│   ├── preprocess_bigearthnet.py
│   ├── zero_shot_test.py
│   ├── train_vqa.py
│   ├── evaluate_vqa.py
│   ├── evaluate_captioning.py
│   ├── optical_sar_poc.py
│   ├── agent_router.py
│   └── benchmark_inference.py
├── checkpoints/
├── results/        # vqa/, captioning_or_grounding/, change_vqa/, optical_sar/, agent/
└── logs/
```

## Day 1 Runbook

```bash
# 0. Environment (NVIDIA DGX Spark / CUDA 12.x container)
nvidia-smi && nvcc --version
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Download datasets into data/ (see docs/DATA_PULL.md for full pull guide, playbook §3 for URLs)
python scripts/verify_datasets.py

# 2. Preprocess (RGB + fused 5-channel)
pip install rasterio
python scripts/preprocess_bigearthnet.py

# 3. Zero-shot baseline
python scripts/zero_shot_test.py

# 4. LoRA train + evaluate
accelerate config
accelerate launch scripts/train_vqa.py --dataset rsvqa --epochs 2 --max_samples 500 --gradient_checkpointing
python scripts/evaluate_vqa.py --checkpoint checkpoints/rsvqa_vqa/best_model --dataset rsvqa

accelerate launch scripts/train_vqa.py --dataset cdvqa --epochs 1 --max_samples 500 --gradient_checkpointing
python scripts/evaluate_vqa.py --checkpoint checkpoints/cdvqa_vqa/best_model --dataset cdvqa

accelerate launch scripts/train_vqa.py --dataset vrsbench --task captioning --epochs 1 --gradient_checkpointing
python scripts/evaluate_captioning.py --checkpoint checkpoints/vrsbench_captioning/best_model

# 5. Optical-SAR PoC
python scripts/optical_sar_poc.py

# 6. Agent routing
python scripts/agent_router.py

# 7. Inference benchmark
python scripts/benchmark_inference.py
```

All metrics land in `results/**.json` — copy them into the §12 tables in the playbook,
then apply the §16 decision framework (STRONG GO / CONDITIONAL GO / NO-GO).

## Stop Conditions

- SAR cannot be geometrically aligned with optical without proprietary tooling → **STOP**
- CDVQA lacks semantic text answers (pixel-level only) → **STOP**
- Zero-shot RSVQA outputs random noise → check image normalization, **INVESTIGATE**
- LoRA loss decreases smoothly past 100 steps → **CONTINUE**

## Base models (per playbook)

- VLM: `Qwen/Qwen-VL-Chat` or `HuggingFaceM4/idefics2-8b`
- Router: `meta-llama/Meta-Llama-3-8B-Instruct`
- LoRA: rank 16, alpha 32, target `q_proj`/`v_proj`, bf16
