# SIH — SatQuery AI Rapid Feasibility Playbook (DGX Spark)

> A feasibility validation playbook to determine whether our team can realistically implement the core technical requirements of the SIH 2026 problem **"SatQuery AI"** using ONLY the prescribed datasets, available open-source models, and an NVIDIA DGX Spark environment.

> [!IMPORTANT]
> This is **NOT** a guide for final project development. This is a rapid feasibility experiment.

**This experiment aims to validate:**

- Capability of prescribed datasets to support the required tasks
- Adaptability of current open-source models to remote-sensing imagery
- Functional single-image VQA
- Functional change-VQA
- Functional captioning
- Functional optical-SAR reasoning
- Basic agentic routing layer functionality
- DGX Spark hardware compatibility and bottlenecks

---

## 2. Experiment Scope & Limitations

> [!WARNING]
> **NO PREDICTED RESULTS:** All result fields, metrics, and tables in this document are intentionally blank. You must run the experiments to obtain the data.

- **DATASET LOCK:** Only BigEarthNet.txt, VRSBench, RSVQA, and CDVQA are permitted. No external datasets, synthetic data, or other Kaggle/government datasets may enter the pipeline.
- **HIDDEN ISRO/SAC DATASET:** The final evaluation relies on hidden Cartosat-2S and RISAT data. **DO NOT** attempt to replicate this. This feasibility study validates our architecture and pipeline, not performance on the hidden final test set.
- **PROTOTYPE ONLY:** We are not building the final GUI, production backend, or full autonomous agent framework at this stage.

---

## 3. Dataset Audit & Role Mapping

A focused audit of the four allowed datasets must be conducted to verify their contents and structure.

| Dataset | Modality | Task | Annotation Type | Official Split | Recommended Feasibility Role |
|---------|----------|------|----------------|----------------|------------------------------|
| **BigEarthNet.txt** | Multi-spectral (Sentinel-2) & SAR (Sentinel-1) | Classification / Image-Text | Multi-labels, text captions (in .txt extension) | Train/Val/Test | Optical-SAR Fusion, RS Domain Adaptation |
| **VRSBench** | Optical | Captioning, VQA, Grounding | Captions, QA pairs, Bounding Boxes | Train/Val/Test | Captioning (Single Image) |
| **RSVQA** | Optical (Low/High Res) | VQA | QA pairs | Train/Val/Test (LR/HR splits) | Single-Image VQA |
| **CDVQA** | Bi-temporal Optical | Change VQA | Temporal Image Pairs, QA pairs | Train/Val/Test | Bi-temporal Change VQA |

> Verify these parameters upon initial download. If any dataset lacks the expected annotations, document the blocker immediately.

### Dataset Download Scripts

#### 3.1 RSVQA (Kaggle)

```bash
mkdir -p data/rsvqa && cd data/rsvqa
# High-Resolution RSVQA
wget https://zenodo.org/records/6344334/files/RSVQA_HR.zip
unzip RSVQA_HR.zip -d hr/
# Verify
ls hr/Images/ | wc -l   # Should contain image files
cat hr/Questions/train.json | python -c "import json,sys; d=json.load(sys.stdin); print(f'Train QA pairs: {len(d)}')"
```

#### 3.2 VRSBench (GitHub / Hugging Face)

```bash
mkdir -p data/vrsbench && cd data/vrsbench
# Clone the VRSBench repository
git clone https://github.com/lx709/VRSBench.git .
# Or download from Hugging Face if available
# Verify
ls images/ | wc -l
python -c "import json; d=json.load(open('captions.json')); print(f'Captions: {len(d)}')"
```

#### 3.3 CDVQA

```bash
mkdir -p data/cdvqa && cd data/cdvqa
# CDVQA is typically available via the paper's official repo
git clone https://github.com/YZHJessica/CDVQA.git .
# Verify: Check for image pairs and QA JSON
ls images/ | head -5
python -c "import json; d=json.load(open('qa_pairs.json')); print(f'QA pairs: {len(d)}')"
```

#### 3.4 BigEarthNet

```bash
mkdir -p data/bigearthnet && cd data/bigearthnet
# Sentinel-2 (Optical)
wget https://bigearth.net/downloads/BigEarthNet-S2-v1.0.tar.gz
tar -xzf BigEarthNet-S2-v1.0.tar.gz
# Sentinel-1 (SAR)
wget https://bigearth.net/downloads/BigEarthNet-S1-v1.0.tar.gz
tar -xzf BigEarthNet-S1-v1.0.tar.gz
# Verify
ls BigEarthNet-S2-v1.0/ | wc -l  # ~590,326 patch folders
ls BigEarthNet-S1-v1.0/ | wc -l
```

#### 3.5 Dataset Verification Script

Run this after downloading all datasets to confirm integrity:

```python
# scripts/verify_datasets.py
import os
import json
from pathlib import Path

def verify_dataset(name, path, expected_keys=None, min_files=0):
    """Verify a dataset directory exists and has minimum expected content."""
    p = Path(path)
    if not p.exists():
        print(f"❌ {name}: Directory not found at {path}")
        return False

    if p.is_dir():
        file_count = sum(1 for _ in p.rglob("*") if _.is_file())
        print(f"{'✅' if file_count >= min_files else '⚠️'} {name}: {file_count} files found (expected >= {min_files})")
    
    # Check JSON annotation files if specified
    if expected_keys:
        for key_file in expected_keys:
            fp = p / key_file
            if fp.exists():
                if fp.suffix == ".json":
                    with open(fp) as f:
                        data = json.load(f)
                    print(f"   ✅ {key_file}: {len(data)} entries")
                else:
                    print(f"   ✅ {key_file}: exists ({fp.stat().st_size / 1e6:.1f} MB)")
            else:
                print(f"   ❌ {key_file}: MISSING")
                return False
    return True

if __name__ == "__main__":
    print("=" * 60)
    print("DATASET VERIFICATION")
    print("=" * 60)
    
    verify_dataset("RSVQA-HR", "data/rsvqa/hr", min_files=100)
    verify_dataset("VRSBench", "data/vrsbench", min_files=50)
    verify_dataset("CDVQA", "data/cdvqa", min_files=50)
    verify_dataset("BigEarthNet-S2", "data/bigearthnet/BigEarthNet-S2-v1.0", min_files=1000)
    verify_dataset("BigEarthNet-S1", "data/bigearthnet/BigEarthNet-S1-v1.0", min_files=1000)
    
    print("\n=" * 60)
    print("Run complete. Fix any ❌ items before proceeding.")
```

```bash
python scripts/verify_datasets.py
```

---

## 4. Capability Breakdown & Experimental Design

### Capability 1: Remote-Sensing Vision-Language Adaptation

| Parameter | Value |
|-----------|-------|
| Dataset | BigEarthNet.txt |
| Input | Multi-spectral / SAR images + Text labels |
| Output | Vector representations / Text classification |
| Candidate Model | Qwen-VL-Chat (Base) or LLaVA-1.5-7B |
| Training Requirement | Parameter-efficient fine-tuning (LoRA) on the vision encoder projection layer |
| Evaluation Method | Loss curve analysis / Text-matching accuracy on a small subset |
| Minimum Experiment | 1,000 samples, 1 epoch |

> [!CAUTION]
> **Major Risk:** VLM natively expects RGB (3-channel). Adapting 10+ channels requires modifying the input convolution layer or early fusion.

---

### Capability 2: Single-Image VQA

| Parameter | Value |
|-----------|-------|
| Dataset | RSVQA (High Resolution subset) |
| Input | Single Optical Image + Text Question |
| Output | Text Answer |
| Candidate Model | Qwen-VL-Chat (Base) |
| Training Requirement | LoRA fine-tuning |
| Evaluation Method | Accuracy (exact string match or relaxed semantic match) |
| Minimum Experiment | 500 QA pairs, LoRA fine-tuning for 2 epochs |

> [!CAUTION]
> **Major Risk:** Model hallucinates standard terrestrial answers instead of top-down remote sensing context.

---

### Capability 3: Captioning (Selected over Grounding)

**Selection Justification:** Captioning is a standard generative text task supported natively by VLMs out-of-the-box. Grounding requires specialized bounding-box extraction heads or coordinate tokenization. For a rapid 4–8 hour feasibility test, captioning provides sufficient proof of visual understanding with far less engineering overhead.

| Parameter | Value |
|-----------|-------|
| Dataset | VRSBench |
| Input | Single Optical Image |
| Output | Descriptive Text Caption |
| Candidate Model | Same as Capability 2 (evaluate zero-shot vs 1-epoch fine-tuned) |
| Evaluation Method | CIDEr / BLEU-4 using standard NLP libraries |

> [!CAUTION]
> **Major Risk:** Model produces generic "satellite image of land" rather than detailed semantic descriptions.

---

### Capability 4: Bi-Temporal Change VQA

| Parameter | Value |
|-----------|-------|
| Dataset | CDVQA |
| Input | Image T1 + Image T2 + Text Question |
| Output | Text Answer explaining the change |
| Candidate Model | LLaVA-NeXT or Idefics2 (models that natively support interleaved multi-image inputs). **Fallback:** Spatial concatenation (stitch T1 and T2 side-by-side into one image) fed to single-image VLM |
| Evaluation Method | Exact match accuracy on change queries |

> [!CAUTION]
> **Major Risk:** Model fails to perform semantic reasoning and instead just reports pixel differences (simple change detection vs change understanding).

---

### Capability 5: Optical-SAR Cross-Modal Analysis

| Parameter | Value |
|-----------|-------|
| Dataset | BigEarthNet (Sentinel-1 SAR + Sentinel-2 Optical pairs) |
| Input | Co-registered Optical Image + SAR Image |
| Output | Joint label/description |
| Approach | Early Fusion — Concatenate RGB (3 channels) + SAR (2 channels: VV, VH) to create a 5-channel tensor |
| Candidate Model | ResNet-50 or a lightweight ViT modified for 5-channel input (proof of concept that data modalities can be fused, since standard VLMs will crash on 5-channel input without architectural modification) |
| Evaluation Method | Classification F1-score comparing Optical-only vs. Optical+SAR |

> [!CAUTION]
> **Major Risk:** Pretrained weights are useless for 5-channel inputs without dropping the first layer.

---

### Capability 6: Agentic Query-to-Tool Routing

| Parameter | Value |
|-----------|-------|
| Input | Natural language query |
| Output | Task Selection (TASK) + Model Selection (MODEL) + Execution Trace |
| Candidate Model | Llama-3-8B-Instruct (Language only) via Zero-Shot Prompting |
| Evaluation Method | Hand-written test set of 20 queries evaluating routing accuracy |

> [!CAUTION]
> **Major Risk:** LLM router hallucinates tasks that do not exist or fails to extract the necessary parameters.

---

## 5. DGX Spark Environment Setup

The DGX Spark provides ample GPU memory, but requires strict containerized execution.

### Step A: Verify Hardware

```bash
# WHAT: Verify GPU availability and memory.
# WHY: DGX Spark resource allocation must be confirmed before loading LLMs.
# EXPECTED OUTPUT: List of NVIDIA GPUs with memory stats.
nvidia-smi

# FIX: If command not found, driver mapping into container has failed.
```

### Step B: Container Setup

Use the official NVIDIA PyTorch container to ensure optimized CUDA/cuDNN.

```bash
# WHAT: Pull and run the PyTorch container.
# WHY: Guarantees compatible CUDA runtime for FlashAttention and PyTorch.
docker run --gpus all -it --rm \
  -v $(pwd)/satquery_feasibility:/workspace \
  nvcr.io/nvidia/pytorch:24.01-py3 bash
```

### Step C: Install Dependencies

```bash
# WHAT: Install required Python libraries.
# WHY: Transformers for VLMs, PEFT for LoRA, evaluate for metrics.
pip install transformers accelerate peft datasets evaluate ninja wandb
pip install flash-attn --no-build-isolation
```

> [!NOTE]
> Verify `flash-attn` installs correctly. If it fails, check `nvcc --version` matches PyTorch's expected CUDA version.

---

## 6. Project Directory Structure

Create this explicitly. Do not add folders for outside datasets.

```
satquery_feasibility/
│
├── data/
│   ├── bigearthnet/
│   ├── vrsbench/
│   ├── rsvqa/
│   └── cdvqa/
│
├── models/
├── configs/
├── scripts/
├── checkpoints/
├── results/
│   ├── bigearthnet_adaptation/
│   ├── vqa/
│   ├── captioning_or_grounding/
│   ├── change_vqa/
│   ├── optical_sar/
│   └── agent/
├── logs/
└── README.md
```

---

## 7. Data Preparation Pipelines

### Multispectral & SAR Data (BigEarthNet)

- **Raw Data:** Sentinel-2 (Optical) and Sentinel-1 (SAR) patches.
- **Preprocessing:**
  - **Optical:** Extract only RGB bands (B04, B03, B02) and scale to `[0, 255]`. Standard VLM vision encoders (CLIP) require 3-channel RGB.
  - **SAR:** Extract VV and VH amplitude. Apply Min-Max normalization to convert raw backscatter values to `[0, 255]`.
- **Split:** Use official `train.csv` / `val.csv`.

```python
# scripts/preprocess_bigearthnet.py
import numpy as np
import rasterio
from pathlib import Path
from PIL import Image
import json

def load_sentinel2_rgb(patch_dir: Path) -> np.ndarray:
    """Extract RGB bands (B04, B03, B02) from a BigEarthNet-S2 patch."""
    bands = []
    for band_name in ["B04", "B03", "B02"]:  # R, G, B
        tif_files = list(patch_dir.glob(f"*_{band_name}.tif"))
        if not tif_files:
            raise FileNotFoundError(f"Band {band_name} not found in {patch_dir}")
        with rasterio.open(tif_files[0]) as src:
            band = src.read(1).astype(np.float32)
        bands.append(band)
    
    rgb = np.stack(bands, axis=-1)  # (H, W, 3)
    # Clip to [0, 10000] (typical Sentinel-2 range) and scale to [0, 255]
    rgb = np.clip(rgb, 0, 10000) / 10000.0 * 255.0
    return rgb.astype(np.uint8)

def load_sentinel1_sar(patch_dir: Path) -> np.ndarray:
    """Extract VV and VH bands from a BigEarthNet-S1 patch."""
    bands = []
    for band_name in ["VV", "VH"]:
        tif_files = list(patch_dir.glob(f"*_{band_name}.tif"))
        if not tif_files:
            raise FileNotFoundError(f"Band {band_name} not found in {patch_dir}")
        with rasterio.open(tif_files[0]) as src:
            band = src.read(1).astype(np.float32)
        bands.append(band)
    
    sar = np.stack(bands, axis=-1)  # (H, W, 2)
    # Min-max normalize each channel independently to [0, 255]
    for c in range(sar.shape[-1]):
        ch = sar[:, :, c]
        ch_min, ch_max = ch.min(), ch.max()
        if ch_max > ch_min:
            sar[:, :, c] = (ch - ch_min) / (ch_max - ch_min) * 255.0
        else:
            sar[:, :, c] = 0
    return sar.astype(np.uint8)

def load_labels(patch_dir: Path) -> list:
    """Load multi-labels from the JSON metadata file."""
    json_files = list(patch_dir.glob("*_labels_metadata.json"))
    if not json_files:
        # Fallback: try .txt label files
        txt_files = list(patch_dir.glob("*.txt"))
        if txt_files:
            return txt_files[0].read_text().strip().split("\n")
        return []
    with open(json_files[0]) as f:
        meta = json.load(f)
    return meta.get("labels", [])

def preprocess_bigearthnet(s2_root: str, s1_root: str, output_dir: str, max_samples: int = 1000):
    """Preprocess BigEarthNet patches and save as RGB PNGs + 5-channel NPY arrays."""
    s2_root = Path(s2_root)
    s1_root = Path(s1_root)
    out = Path(output_dir)
    (out / "rgb").mkdir(parents=True, exist_ok=True)
    (out / "fused").mkdir(parents=True, exist_ok=True)
    
    records = []
    s2_patches = sorted(s2_root.iterdir())[:max_samples]
    
    for s2_patch in s2_patches:
        if not s2_patch.is_dir():
            continue
        patch_name = s2_patch.name
        # Find corresponding S1 patch (naming convention: replace S2 with S1)
        s1_patch_name = patch_name.replace("_S2", "_S1")
        s1_patch = s1_root / s1_patch_name
        
        try:
            rgb = load_sentinel2_rgb(s2_patch)
            labels = load_labels(s2_patch)
            
            # Save RGB image
            Image.fromarray(rgb).save(out / "rgb" / f"{patch_name}.png")
            
            # If SAR exists, create fused 5-channel array
            if s1_patch.exists():
                sar = load_sentinel1_sar(s1_patch)
                # Resize SAR to match RGB dimensions if needed
                if sar.shape[:2] != rgb.shape[:2]:
                    sar_img = Image.fromarray(sar[:, :, 0])
                    sar_img = sar_img.resize((rgb.shape[1], rgb.shape[0]))
                    sar_resized = np.stack([
                        np.array(sar_img),
                        np.array(Image.fromarray(sar[:, :, 1]).resize((rgb.shape[1], rgb.shape[0])))
                    ], axis=-1)
                    sar = sar_resized
                fused = np.concatenate([rgb, sar], axis=-1)  # (H, W, 5)
                np.save(out / "fused" / f"{patch_name}.npy", fused)
            
            records.append({"patch": patch_name, "labels": labels, "has_sar": s1_patch.exists()})
        except Exception as e:
            print(f"⚠️ Skipping {patch_name}: {e}")
    
    # Save metadata
    with open(out / "metadata.json", "w") as f:
        json.dump(records, f, indent=2)
    print(f"✅ Preprocessed {len(records)} patches → {output_dir}")

if __name__ == "__main__":
    preprocess_bigearthnet(
        s2_root="data/bigearthnet/BigEarthNet-S2-v1.0",
        s1_root="data/bigearthnet/BigEarthNet-S1-v1.0",
        output_dir="data/bigearthnet/processed",
        max_samples=1000  # Start with 1000 for feasibility
    )
```

### VQA & Captioning Data (RSVQA, VRSBench, CDVQA)

- **Raw Data:** Images and JSON files containing QA/Captions.
- **Preprocessing:**
  1. Load JSON.
  2. Format into HuggingFace `datasets` format: `{"image": <PIL.Image>, "text": "Question: ... Answer: ..."}`
  3. For **CDVQA (Bi-temporal):** Spatially concatenate T1 and T2 images side-by-side using PIL to create a single image. Update prompt: *"Based on the left image (Time 1) and right image (Time 2)..."*

#### RSVQA Dataset Class

```python
# scripts/datasets/rsvqa_dataset.py
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
from transformers import AutoProcessor

class RSVQADataset(Dataset):
    """PyTorch Dataset for RSVQA High-Resolution VQA."""
    
    def __init__(self, data_dir: str, split: str = "train", processor=None, max_samples: int = None):
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / "Images"
        self.processor = processor
        
        # Load questions and answers
        with open(self.data_dir / "Questions" / f"{split}.json") as f:
            questions = json.load(f)
        with open(self.data_dir / "Answers" / f"{split}.json") as f:
            answers = json.load(f)
        
        # Merge questions and answers by ID
        answer_map = {a["question_id"]: a["answer"] for a in answers}
        self.samples = []
        for q in questions:
            if q["question_id"] in answer_map:
                self.samples.append({
                    "image_id": q["image_id"],
                    "question": q["question"],
                    "answer": answer_map[q["question_id"]],
                })
        
        if max_samples:
            self.samples = self.samples[:max_samples]
        
        print(f"✅ RSVQA [{split}]: {len(self.samples)} QA pairs loaded")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image_path = self.image_dir / f"{sample['image_id']}.jpg"
        if not image_path.exists():
            image_path = self.image_dir / f"{sample['image_id']}.png"
        image = Image.open(image_path).convert("RGB")
        
        # Format prompt for VLM
        prompt = f"Question: {sample['question']}\nAnswer:"
        full_text = f"Question: {sample['question']}\nAnswer: {sample['answer']}"
        
        if self.processor:
            inputs = self.processor(
                images=image,
                text=prompt,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=256,
            )
            # Squeeze batch dimension
            inputs = {k: v.squeeze(0) for k, v in inputs.items()}
            inputs["labels"] = inputs["input_ids"].clone()
            inputs["answer"] = sample["answer"]
            return inputs
        
        return {"image": image, "prompt": prompt, "answer": sample["answer"]}
```

#### CDVQA Dataset Class (Bi-Temporal with Spatial Concatenation)

```python
# scripts/datasets/cdvqa_dataset.py
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
import numpy as np

class CDVQADataset(Dataset):
    """PyTorch Dataset for CDVQA with side-by-side temporal concatenation."""
    
    def __init__(self, data_dir: str, split: str = "train", processor=None, max_samples: int = None):
        self.data_dir = Path(data_dir)
        self.processor = processor
        
        # Load QA pairs
        with open(self.data_dir / f"{split}_qa.json") as f:
            self.qa_data = json.load(f)
        
        if max_samples:
            self.qa_data = self.qa_data[:max_samples]
        
        print(f"✅ CDVQA [{split}]: {len(self.qa_data)} QA pairs loaded")
    
    def _concatenate_temporal(self, img_t1: Image.Image, img_t2: Image.Image) -> Image.Image:
        """Concatenate T1 and T2 images side-by-side."""
        # Resize both to same height
        target_h = 256
        target_w = 256
        img_t1 = img_t1.resize((target_w, target_h))
        img_t2 = img_t2.resize((target_w, target_h))
        
        # Create side-by-side concatenation
        concat = Image.new("RGB", (target_w * 2, target_h))
        concat.paste(img_t1, (0, 0))
        concat.paste(img_t2, (target_w, 0))
        return concat
    
    def __len__(self):
        return len(self.qa_data)
    
    def __getitem__(self, idx):
        sample = self.qa_data[idx]
        
        # Load temporal image pair
        img_t1 = Image.open(self.data_dir / "images" / sample["img_T1"]).convert("RGB")
        img_t2 = Image.open(self.data_dir / "images" / sample["img_T2"]).convert("RGB")
        
        # Spatial concatenation: T1 (left) | T2 (right)
        concat_image = self._concatenate_temporal(img_t1, img_t2)
        
        # Prompt with explicit spatial instruction
        prompt = (
            f"The left half shows the area at Time 1 and the right half shows "
            f"the same area at Time 2. Question: {sample['question']}\nAnswer:"
        )
        
        if self.processor:
            inputs = self.processor(
                images=concat_image,
                text=prompt,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=256,
            )
            inputs = {k: v.squeeze(0) for k, v in inputs.items()}
            inputs["labels"] = inputs["input_ids"].clone()
            inputs["answer"] = sample["answer"]
            return inputs
        
        return {"image": concat_image, "prompt": prompt, "answer": sample["answer"]}
```

#### VRSBench Captioning Dataset Class

```python
# scripts/datasets/vrsbench_caption_dataset.py
import json
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path

class VRSBenchCaptionDataset(Dataset):
    """PyTorch Dataset for VRSBench image captioning."""
    
    def __init__(self, data_dir: str, split: str = "train", processor=None, max_samples: int = None):
        self.data_dir = Path(data_dir)
        self.processor = processor
        
        with open(self.data_dir / "captions.json") as f:
            all_captions = json.load(f)
        
        # Filter by split if split info is available
        if isinstance(all_captions, dict) and split in all_captions:
            self.samples = all_captions[split]
        elif isinstance(all_captions, list):
            # Simple split: 80/10/10
            n = len(all_captions)
            if split == "train":
                self.samples = all_captions[:int(0.8 * n)]
            elif split == "val":
                self.samples = all_captions[int(0.8 * n):int(0.9 * n)]
            else:
                self.samples = all_captions[int(0.9 * n):]
        
        if max_samples:
            self.samples = self.samples[:max_samples]
        
        print(f"✅ VRSBench Captioning [{split}]: {len(self.samples)} samples loaded")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(self.data_dir / "images" / sample["image"]).convert("RGB")
        prompt = "Describe this satellite image in detail."
        caption = sample["caption"]
        
        if self.processor:
            inputs = self.processor(
                images=image,
                text=prompt,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=256,
            )
            inputs = {k: v.squeeze(0) for k, v in inputs.items()}
            inputs["labels"] = inputs["input_ids"].clone()
            inputs["caption"] = caption
            return inputs
        
        return {"image": image, "prompt": prompt, "caption": caption}
```

---

## 8. Training & Evaluation Configuration

For LoRA fine-tuning on DGX Spark (starting parameters):

| Parameter | Value |
|-----------|-------|
| Base Model | `Qwen/Qwen-VL-Chat` or `HuggingFaceM4/idefics2-8b` |
| Method | LoRA (Rank = 16, Alpha = 32) |
| Target Modules | `q_proj`, `v_proj` (Vision/Language cross-attention layers) |
| Batch Size | 4 to 8 per GPU (adjust based on OOM errors) |
| Learning Rate | `2e-5` (starting value) |
| Optimizer | AdamW |
| Precision | `bfloat16` (highly recommended for DGX architecture) |
| Epochs | 1 to 2 (feasibility proof only) |

### 8.1 LoRA Training Script

```python
# scripts/train_vqa.py
"""
LoRA fine-tuning script for VQA on DGX Spark.
Usage:
  accelerate launch scripts/train_vqa.py --dataset rsvqa --epochs 2
  accelerate launch scripts/train_vqa.py --dataset cdvqa --epochs 1
  accelerate launch scripts/train_vqa.py --dataset vrsbench --task captioning --epochs 1
"""
import argparse
import torch
import os
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from accelerate import Accelerator
import json
from datetime import datetime

# Import dataset classes
from datasets.rsvqa_dataset import RSVQADataset
from datasets.cdvqa_dataset import CDVQADataset
from datasets.vrsbench_caption_dataset import VRSBenchCaptionDataset

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen-VL-Chat")
    parser.add_argument("--dataset", type=str, required=True, choices=["rsvqa", "cdvqa", "vrsbench"])
    parser.add_argument("--task", type=str, default="vqa", choices=["vqa", "captioning"])
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    return parser.parse_args()

def main():
    args = parse_args()
    accelerator = Accelerator(mixed_precision="bf16")
    
    # Resolve data directory
    data_dirs = {
        "rsvqa": "data/rsvqa/hr",
        "cdvqa": "data/cdvqa",
        "vrsbench": "data/vrsbench",
    }
    data_dir = args.data_dir or data_dirs[args.dataset]
    
    # ── Load Model & Processor ──
    accelerator.print(f"📥 Loading model: {args.model_name}")
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    # ── Apply LoRA ──
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "v_proj"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # ── Load Dataset ──
    if args.dataset == "rsvqa":
        train_dataset = RSVQADataset(data_dir, "train", processor, max_samples=args.max_samples)
        val_dataset = RSVQADataset(data_dir, "val", processor, max_samples=args.max_samples // 5)
    elif args.dataset == "cdvqa":
        train_dataset = CDVQADataset(data_dir, "train", processor, max_samples=args.max_samples)
        val_dataset = CDVQADataset(data_dir, "val", processor, max_samples=args.max_samples // 5)
    elif args.dataset == "vrsbench":
        train_dataset = VRSBenchCaptionDataset(data_dir, "train", processor, max_samples=args.max_samples)
        val_dataset = VRSBenchCaptionDataset(data_dir, "val", processor, max_samples=args.max_samples // 5)
    
    def collate_fn(batch):
        """Custom collate that handles variable-length sequences."""
        keys = [k for k in batch[0].keys() if k not in ("answer", "caption")]
        collated = {}
        for k in keys:
            collated[k] = torch.stack([item[k] for item in batch])
        return collated
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    # ── Optimizer & Scheduler ──
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps)
    
    # ── Prepare with Accelerator ──
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )
    
    # ── Training Loop ──
    save_dir = Path(args.output_dir) / f"{args.dataset}_{args.task}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    best_val_loss = float("inf")
    train_log = []
    
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        for step, batch in enumerate(train_loader):
            outputs = model(**batch)
            loss = outputs.loss
            accelerator.backward(loss)
            
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
            epoch_loss += loss.item()
            
            if step % 10 == 0:
                accelerator.print(
                    f"  Epoch {epoch+1}/{args.epochs} | Step {step}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
                )
        
        avg_train_loss = epoch_loss / len(train_loader)
        
        # ── Validation ──
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(**batch)
                val_loss += outputs.loss.item()
        avg_val_loss = val_loss / len(val_loader)
        
        accelerator.print(
            f"\n📊 Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f} | Val Loss = {avg_val_loss:.4f}\n"
        )
        
        train_log.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
        })
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            accelerator.print(f"💾 Saving best model (val_loss={avg_val_loss:.4f})")
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.save_pretrained(save_dir / "best_model")
            processor.save_pretrained(save_dir / "best_model")
    
    # Save training log
    with open(save_dir / "training_log.json", "w") as f:
        json.dump(train_log, f, indent=2)
    
    accelerator.print(f"\n✅ Training complete. Best model saved to {save_dir / 'best_model'}")

if __name__ == "__main__":
    main()
```

### 8.2 Zero-Shot Inference Test

Run this **before** training to establish a zero-shot baseline:

```python
# scripts/zero_shot_test.py
"""Quick zero-shot inference test on a single RSVQA image."""
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
from pathlib import Path
import glob

def run_zero_shot(model_name: str = "Qwen/Qwen-VL-Chat", image_dir: str = "data/rsvqa/hr/Images"):
    print(f"📥 Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    
    # Find first available image
    images = glob.glob(f"{image_dir}/*.*")
    if not images:
        print(f"❌ No images found in {image_dir}")
        return
    
    image = Image.open(images[0]).convert("RGB")
    print(f"🖼️  Using image: {images[0]}")
    
    # Test queries
    test_queries = [
        "What is in this image?",
        "What is the main land cover type?",
        "How many buildings are visible?",
        "Is there water in this image?",
    ]
    
    for query in test_queries:
        inputs = processor(images=image, text=f"Question: {query}\nAnswer:", return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=50)
        
        response = processor.decode(output_ids[0], skip_special_tokens=True)
        print(f"\n  Q: {query}")
        print(f"  A: {response}")
    
    print("\n✅ Zero-shot test complete. Check if answers are RS-relevant or generic hallucinations.")

if __name__ == "__main__":
    run_zero_shot()
```

### 8.3 Evaluation Scripts

#### VQA Evaluation (Exact Match + Relaxed Match)

```python
# scripts/evaluate_vqa.py
"""
Evaluate VQA performance using exact match and relaxed string matching.
Usage:
  python scripts/evaluate_vqa.py --checkpoint checkpoints/rsvqa_vqa/best_model --dataset rsvqa
  python scripts/evaluate_vqa.py --checkpoint checkpoints/cdvqa_vqa/best_model --dataset cdvqa
"""
import argparse
import json
import re
import torch
from pathlib import Path
from transformers import AutoModelForVision2Seq, AutoProcessor
from torch.utils.data import DataLoader
from datasets.rsvqa_dataset import RSVQADataset
from datasets.cdvqa_dataset import CDVQADataset

def normalize_answer(text: str) -> str:
    """Normalize text for comparison: lowercase, strip punctuation and whitespace."""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def evaluate(args):
    # Load model
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    
    # Load dataset
    data_dirs = {"rsvqa": "data/rsvqa/hr", "cdvqa": "data/cdvqa"}
    data_dir = args.data_dir or data_dirs[args.dataset]
    
    if args.dataset == "rsvqa":
        dataset = RSVQADataset(data_dir, "val", processor=None, max_samples=args.max_samples)
    elif args.dataset == "cdvqa":
        dataset = CDVQADataset(data_dir, "val", processor=None, max_samples=args.max_samples)
    
    # Evaluate
    exact_matches = 0
    relaxed_matches = 0
    total = 0
    results = []
    
    for i in range(len(dataset)):
        sample = dataset[i]
        image = sample["image"]
        prompt = sample["prompt"]
        gt_answer = sample["answer"]
        
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=50)
        pred_answer = processor.decode(output_ids[0], skip_special_tokens=True)
        
        # Extract just the answer part (after "Answer:")
        if "Answer:" in pred_answer:
            pred_answer = pred_answer.split("Answer:")[-1].strip()
        
        norm_pred = normalize_answer(pred_answer)
        norm_gt = normalize_answer(gt_answer)
        
        exact = norm_pred == norm_gt
        relaxed = norm_gt in norm_pred or norm_pred in norm_gt
        
        exact_matches += int(exact)
        relaxed_matches += int(relaxed)
        total += 1
        
        results.append({
            "question": prompt,
            "gt_answer": gt_answer,
            "pred_answer": pred_answer,
            "exact_match": exact,
            "relaxed_match": relaxed,
        })
        
        if i < 5:  # Print first 5 examples
            print(f"\n  GT: {gt_answer} | Pred: {pred_answer} | {'✅' if exact else '❌'}")
    
    # Report
    exact_acc = exact_matches / total * 100
    relaxed_acc = relaxed_matches / total * 100
    print(f"\n{'='*50}")
    print(f"VQA Evaluation — {args.dataset.upper()}")
    print(f"{'='*50}")
    print(f"  Exact Match Accuracy:   {exact_acc:.2f}% ({exact_matches}/{total})")
    print(f"  Relaxed Match Accuracy: {relaxed_acc:.2f}% ({relaxed_matches}/{total})")
    
    # Save results
    output_path = Path(f"results/vqa/{args.dataset}_eval.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "exact_match_accuracy": exact_acc,
            "relaxed_match_accuracy": relaxed_acc,
            "total_samples": total,
            "predictions": results,
        }, f, indent=2)
    print(f"  Results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True, choices=["rsvqa", "cdvqa"])
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--max_samples", type=int, default=200)
    evaluate(parser.parse_args())
```

#### Captioning Evaluation (BLEU / CIDEr)

```python
# scripts/evaluate_captioning.py
"""
Evaluate captioning on VRSBench using BLEU score.
Usage:
  python scripts/evaluate_captioning.py --checkpoint checkpoints/vrsbench_captioning/best_model
"""
import argparse
import json
import torch
from pathlib import Path
from transformers import AutoModelForVision2Seq, AutoProcessor
from datasets.vrsbench_caption_dataset import VRSBenchCaptionDataset
import evaluate

def run_eval(args):
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    
    dataset = VRSBenchCaptionDataset(
        args.data_dir or "data/vrsbench", "val", processor=None, max_samples=args.max_samples
    )
    
    bleu_metric = evaluate.load("bleu")
    predictions = []
    references = []
    
    for i in range(len(dataset)):
        sample = dataset[i]
        inputs = processor(images=sample["image"], text=sample["prompt"], return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=100)
        pred_caption = processor.decode(output_ids[0], skip_special_tokens=True)
        
        predictions.append(pred_caption)
        references.append([sample["caption"]])
        
        if i < 3:
            print(f"\n  GT:   {sample['caption']}")
            print(f"  Pred: {pred_caption}")
    
    # Compute BLEU
    results = bleu_metric.compute(predictions=predictions, references=references)
    print(f"\n{'='*50}")
    print(f"Captioning Evaluation — VRSBench")
    print(f"{'='*50}")
    print(f"  BLEU-1: {results['precisions'][0]:.4f}")
    print(f"  BLEU-4: {results['precisions'][3]:.4f}")
    print(f"  BLEU (overall): {results['bleu']:.4f}")
    
    output_path = Path("results/captioning_or_grounding/vrsbench_eval.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"bleu": results["bleu"], "bleu_precisions": results["precisions"], "total_samples": len(predictions)}, f, indent=2)
    print(f"  Results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--max_samples", type=int, default=100)
    run_eval(parser.parse_args())
```

### 8.4 Optical-SAR Fusion Proof-of-Concept

```python
# scripts/optical_sar_poc.py
"""
Proof-of-concept: Does SAR data improve classification over RGB-only?
Trains a lightweight CNN on 3-channel (RGB) vs 5-channel (RGB+SAR) features.
Usage:
  python scripts/optical_sar_poc.py
"""
import json
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import LabelEncoder


class BigEarthNetDataset(Dataset):
    """Load preprocessed BigEarthNet patches (RGB or fused 5-channel)."""
    
    def __init__(self, processed_dir: str, mode: str = "rgb"):
        self.processed_dir = Path(processed_dir)
        self.mode = mode  # "rgb" or "fused"
        
        with open(self.processed_dir / "metadata.json") as f:
            self.metadata = json.load(f)
        
        # Filter: only patches with SAR if fused mode
        if mode == "fused":
            self.metadata = [m for m in self.metadata if m["has_sar"]]
        
        # Encode labels (use first label for simplicity)
        all_labels = [m["labels"][0] if m["labels"] else "unknown" for m in self.metadata]
        self.le = LabelEncoder().fit(all_labels)
        self.labels = self.le.transform(all_labels)
        self.num_classes = len(self.le.classes_)
        
        print(f"✅ BigEarthNet [{mode}]: {len(self.metadata)} patches, {self.num_classes} classes")
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        patch_name = self.metadata[idx]["patch"]
        
        if self.mode == "fused":
            data = np.load(self.processed_dir / "fused" / f"{patch_name}.npy")
            tensor = torch.from_numpy(data).permute(2, 0, 1).float() / 255.0  # (5, H, W)
        else:
            img = Image.open(self.processed_dir / "rgb" / f"{patch_name}.png")
            data = np.array(img)
            tensor = torch.from_numpy(data).permute(2, 0, 1).float() / 255.0  # (3, H, W)
        
        # Resize to 64x64 for quick training
        tensor = torch.nn.functional.interpolate(tensor.unsqueeze(0), size=(64, 64)).squeeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor, label


class SimpleCNN(nn.Module):
    """Tiny CNN for quick classification feasibility test."""
    
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def train_and_evaluate(mode: str, processed_dir: str, epochs: int = 10):
    """Train a small CNN and return F1 score."""
    dataset = BigEarthNetDataset(processed_dir, mode=mode)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    
    in_channels = 5 if mode == "fused" else 3
    model = SimpleCNN(in_channels, dataset.num_classes).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    
    # Train
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.cuda(), y.cuda()
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
    # Evaluate
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in val_loader:
            preds = model(x.cuda()).argmax(dim=1).cpu()
            all_preds.extend(preds.numpy())
            all_labels.extend(y.numpy())
    
    f1 = f1_score(all_labels, all_preds, average="macro")
    return f1


if __name__ == "__main__":
    processed_dir = "data/bigearthnet/processed"
    
    print("\n" + "="*50)
    print("OPTICAL-SAR FUSION PROOF-OF-CONCEPT")
    print("="*50)
    
    f1_rgb = train_and_evaluate("rgb", processed_dir)
    print(f"\n  RGB-only F1 (macro):     {f1_rgb:.4f}")
    
    f1_fused = train_and_evaluate("fused", processed_dir)
    print(f"  RGB+SAR fused F1 (macro): {f1_fused:.4f}")
    
    delta = f1_fused - f1_rgb
    print(f"\n  Delta (Fused - RGB):      {delta:+.4f}")
    print(f"  Verdict: {'✅ SAR adds value' if delta > 0.01 else '⚠️ SAR benefit inconclusive'}")
    
    # Save results
    results = {"rgb_f1": f1_rgb, "fused_f1": f1_fused, "delta": delta}
    output_path = Path("results/optical_sar/poc_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {output_path}")
```

---

## 9. Agent Controller Proof of Concept

**Script:** `scripts/agent_router.py`

Build a deterministic routing layer using an LLM. Provide a system prompt with exact tool definitions:

- `SINGLE_IMAGE_VQA`
- `CHANGE_VQA`
- `CAPTIONING`
- `OPTICAL_SAR`

**Input queries to test** (do not run on external data):

1. *"What is the main land cover in this image?"*
2. *"Describe this scene in detail."*
3. *"What changed between these two satellite images?"*
4. *"Use the optical and SAR images to analyze the region."*

> The script must print a JSON object containing the predicted task.

```python
# scripts/agent_router.py
"""
Agentic query-to-tool routing proof-of-concept.
Uses Llama-3-8B-Instruct (or any instruction-tuned LLM) with zero-shot prompting.

Usage:
  python scripts/agent_router.py
  python scripts/agent_router.py --model meta-llama/Meta-Llama-3-8B-Instruct
"""
import argparse
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

SYSTEM_PROMPT = """You are a satellite image analysis router. Given a user query, you must select EXACTLY ONE task from the following tools:

1. SINGLE_IMAGE_VQA — Answer questions about a single satellite image (land cover, objects, counts, presence/absence).
2. CHANGE_VQA — Answer questions about changes between two satellite images taken at different times.
3. CAPTIONING — Generate a detailed text description of a single satellite image.
4. OPTICAL_SAR — Analyze a region using both optical (RGB) and SAR (radar) imagery for cross-modal insights.

Respond with ONLY a JSON object in this exact format:
{"task": "<TASK_NAME>", "reasoning": "<one sentence explanation>"}

Do not include any other text."""

TEST_QUERIES = [
    "What is the main land cover in this image?",
    "Describe this scene in detail.",
    "What changed between these two satellite images?",
    "Use the optical and SAR images to analyze the region.",
    "How many buildings are visible?",
    "Is there water present in this satellite photo?",
    "Compare the before and after images of this urban area.",
    "Generate a caption for this remote sensing image.",
    "What differences can you observe between the two time periods?",
    "Analyze the radar and optical data for vegetation patterns.",
    "What type of agriculture is shown here?",
    "Describe the land use changes visible in these temporal images.",
    "Provide a summary description of what this satellite captures.",
    "What is the dominant feature in this SAR image compared to optical?",
    "Count the number of roads in this image.",
    "Has deforestation occurred between these two dates?",
    "Give a detailed caption of this aerial photograph.",
    "What can be inferred by combining radar and optical views?",
    "Are there any new constructions visible in the second image?",
    "What is the overall scene depicted in this satellite image?",
]

EXPECTED_TASKS = [
    "SINGLE_IMAGE_VQA", "CAPTIONING", "CHANGE_VQA", "OPTICAL_SAR",
    "SINGLE_IMAGE_VQA", "SINGLE_IMAGE_VQA", "CHANGE_VQA", "CAPTIONING",
    "CHANGE_VQA", "OPTICAL_SAR", "SINGLE_IMAGE_VQA", "CHANGE_VQA",
    "CAPTIONING", "OPTICAL_SAR", "SINGLE_IMAGE_VQA", "CHANGE_VQA",
    "CAPTIONING", "OPTICAL_SAR", "CHANGE_VQA", "SINGLE_IMAGE_VQA",
]


def route_query(model, tokenizer, query: str) -> dict:
    """Send a query through the router and parse the JSON response."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.1,
            do_sample=False,
        )
    
    response = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    
    # Parse JSON from response
    try:
        # Try to extract JSON from the response
        json_start = response.find("{")
        json_end = response.rfind("}") + 1
        if json_start != -1 and json_end > json_start:
            result = json.loads(response[json_start:json_end])
            return result
    except json.JSONDecodeError:
        pass
    
    return {"task": "PARSE_ERROR", "reasoning": f"Could not parse: {response[:100]}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    args = parser.parse_args()
    
    print(f"📥 Loading router model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    
    # Run all test queries
    correct = 0
    total = len(TEST_QUERIES)
    results = []
    
    print(f"\n{'='*80}")
    print(f"AGENT ROUTING TEST — {total} Queries")
    print(f"{'='*80}")
    
    for i, (query, expected) in enumerate(zip(TEST_QUERIES, EXPECTED_TASKS)):
        result = route_query(model, tokenizer, query)
        predicted = result.get("task", "UNKNOWN")
        is_correct = predicted == expected
        correct += int(is_correct)
        
        status = "✅" if is_correct else "❌"
        print(f"  {status} [{i+1:02d}] Q: \"{query[:60]}...\"")
        print(f"       Expected: {expected} | Predicted: {predicted}")
        
        results.append({
            "query": query,
            "expected_task": expected,
            "predicted_task": predicted,
            "correct": is_correct,
            "reasoning": result.get("reasoning", ""),
        })
    
    accuracy = correct / total * 100
    print(f"\n{'='*80}")
    print(f"  Routing Accuracy: {accuracy:.1f}% ({correct}/{total})")
    print(f"  Verdict: {'✅ PASS (>90%)' if accuracy >= 90 else '⚠️ NEEDS IMPROVEMENT' if accuracy >= 70 else '❌ FAIL'}")
    print(f"{'='*80}")
    
    # Save results
    output_path = Path("results/agent/routing_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"accuracy": accuracy, "correct": correct, "total": total, "results": results}, f, indent=2)
    print(f"  Results saved to {output_path}")


if __name__ == "__main__":
    main()
```

---

## 10. Compute & Time Budget (4–8 Hours)

### ✅ MUST RUN (Crucial for decision)

| Task | Time |
|------|------|
| Dataset verification | 0.5 hr |
| Sample inference on pre-trained VLM | 0.5 hr |
| Single-image VQA LoRA baseline | 1.5 hr |
| Change VQA baseline (spatial concatenation approach) | 1.5 hr |
| Agent routing script | 1.0 hr |

### 🔶 SHOULD RUN (Strong evidence)

| Task | Time |
|------|------|
| Optical-SAR feature fusion proof-of-concept | 1.0 hr |
| VRSBench captioning metric calculation | 1.0 hr |

### ⚪ OPTIONAL (If time permits)

| Task | Time |
|------|------|
| Inference latency benchmarking | 0.5 hr |

---

## 11. Experiment Stop Conditions

| Condition | Action |
|-----------|--------|
| BigEarthNet SAR data cannot be aligned with Optical data geometrically without specialized proprietary software | **STOP** |
| CDVQA annotations evaluate purely pixel-level changes rather than semantic text descriptions | **STOP** |
| Base VLM outputs random noise during zero-shot inference on RSVQA | **INVESTIGATE** — check image normalization |
| LoRA training loss decreases smoothly after 100 steps | **CONTINUE** |

---

## 12. Blank Result Tables

> [!IMPORTANT]
> **DO NOT FILL** until experiments are completed.

### Single-Image VQA (RSVQA)

| Model | Dataset | Metric | Result | Latency | GPU Memory |
|-------|---------|--------|--------|---------|------------|
| | | | | | |

### Captioning (VRSBench)

| Model | Metric | Result | Latency | GPU Memory |
|-------|--------|--------|---------|------------|
| | | | | |

### Change VQA (CDVQA)

| Model | Metric | Result | Latency | GPU Memory |
|-------|--------|--------|---------|------------|
| | | | | |

### Optical-SAR Fusion Proof-of-Concept

| Approach | Metric | Result | Latency | GPU Memory |
|----------|--------|--------|---------|------------|
| | | | | |

### Agent Routing Test

| Query | Expected Task | Predicted Task | Correct? |
|-------|---------------|----------------|----------|
| | | | |

### Feasibility Checklist

| Capability | Experiment Completed? | Result | Feasible? | Main Issue |
|------------|----------------------|--------|-----------|------------|
| Remote-sensing adaptation | | | | |
| Single-image VQA | | | | |
| Captioning/Grounding | | | | |
| Change VQA | | | | |
| Optical-SAR | | | | |
| Agentic routing | | | | |

### SIH Requirement Checklist

| SIH Requirement | How We Test It | Evidence | Status |
|-----------------|---------------|----------|--------|
| Remote-sensing adaptation | | | |
| Single-image VQA | | | |
| Captioning/grounding | | | |
| Change understanding | | | |
| Optical-SAR analysis | | | |
| Agentic orchestration | | | |
| Visual evidence | | | |
| Confidence | | | |
| Execution trace | | | |

---

## 13. Critical Risk Analysis to Investigate

| Risk | Description |
|------|-------------|
| **Multimodal Input Handling** | Can the chosen VLM handle >3 channel inputs for SAR fusion, or does it strictly force RGB down-sampling? |
| **Temporal Reasoning Difficulty** | Does concatenating T1 and T2 images side-by-side confuse the VLM's positional embeddings? |
| **Mismatch with ISRO/SAC Data** | Will models fine-tuned on Sentinel (10m) resolution fail on Cartosat-2S (sub-meter) resolution? |
| **Model Memory Requirements** | Do 8B+ parameter VLMs exceed DGX Spark memory limits when processing high-res satellite imagery and KV-caches? |

---

## 14. What We Are NOT Building Now

> [!WARNING]
> This feasibility study explicitly **DOES NOT** include:

- Final graphical user interfaces (GUI)
- Production-ready backend APIs
- Complete autonomous agent frameworks (LangChain/AutoGPT)
- Production deployment configs
- Attempts to simulate or reverse-engineer the hidden ISRO/SAC evaluation data
- Large-scale hyperparameter optimization sweeps

---

## 15. Start Here — DGX Spark Day 1 Execution

| Step | Action | Command | Verification |
|------|--------|---------|---------------|
| **1** | Verify DGX Spark Environment | `nvidia-smi && nvcc --version` | Ensure GPUs are visible and CUDA versions match |
| **2** | Setup Project Structure | `mkdir -p satquery_feasibility/{data/{bigearthnet,vrsbench,rsvqa,cdvqa},models,configs,scripts/datasets,checkpoints,results/{bigearthnet_adaptation,vqa,captioning_or_grounding,change_vqa,optical_sar,agent},logs}` | Run `tree satquery_feasibility` |
| **3** | Download Datasets | See Section 3 download scripts | `python scripts/verify_datasets.py` |
| **4** | Preprocess BigEarthNet | `python scripts/preprocess_bigearthnet.py` | Check `data/bigearthnet/processed/metadata.json` |
| **5** | Zero-Shot Test | `python scripts/zero_shot_test.py` | Note if answers are RS-relevant or hallucinated |
| **6** | Train RSVQA (LoRA) | `accelerate launch scripts/train_vqa.py --dataset rsvqa --epochs 2 --max_samples 500` | Monitor loss in terminal. Check `checkpoints/rsvqa_vqa/training_log.json` |
| **7** | Evaluate RSVQA | `python scripts/evaluate_vqa.py --checkpoint checkpoints/rsvqa_vqa/best_model --dataset rsvqa` | Check `results/vqa/rsvqa_eval.json` |
| **8** | Train CDVQA (LoRA) | `accelerate launch scripts/train_vqa.py --dataset cdvqa --epochs 1 --max_samples 500` | Check `checkpoints/cdvqa_vqa/training_log.json` |
| **9** | Evaluate CDVQA | `python scripts/evaluate_vqa.py --checkpoint checkpoints/cdvqa_vqa/best_model --dataset cdvqa` | Check `results/vqa/cdvqa_eval.json` |
| **10** | Train VRSBench Captioning | `accelerate launch scripts/train_vqa.py --dataset vrsbench --task captioning --epochs 1` | Check `checkpoints/vrsbench_captioning/training_log.json` |
| **11** | Evaluate Captioning | `python scripts/evaluate_captioning.py --checkpoint checkpoints/vrsbench_captioning/best_model` | Check `results/captioning_or_grounding/vrsbench_eval.json` |
| **12** | Optical-SAR PoC | `python scripts/optical_sar_poc.py` | Check `results/optical_sar/poc_results.json` |
| **13** | Agent Routing | `python scripts/agent_router.py` | Check `results/agent/routing_results.json` |
| **14** | Inference Benchmark | `python scripts/benchmark_inference.py` | Check `results/benchmark_results.json` |
| **15** | Fill Feasibility Tables | Collect all JSON results from `results/` and fill tables in Section 12 | — |

### Inference Benchmarking Script

```python
# scripts/benchmark_inference.py
"""
Measure batch-1 inference latency and GPU memory on DGX Spark.
Usage:
  python scripts/benchmark_inference.py
  python scripts/benchmark_inference.py --checkpoint checkpoints/rsvqa_vqa/best_model --warmup 50 --iterations 200
"""
import argparse
import json
import time
import torch
import numpy as np
from pathlib import Path
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image


def benchmark(args):
    # Load model
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    
    # Create a dummy input (256x256 RGB image)
    dummy_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    dummy_prompt = "Question: What is in this image?\nAnswer:"
    
    inputs = processor(images=dummy_image, text=dummy_prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    # Reset GPU memory stats
    torch.cuda.reset_peak_memory_stats()
    
    # Warmup
    print(f"🔥 Warming up ({args.warmup} iterations)...")
    for _ in range(args.warmup):
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=50)
        torch.cuda.synchronize()
    
    # Benchmark
    print(f"⏱️  Benchmarking ({args.iterations} iterations)...")
    latencies = []
    for i in range(args.iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=50)
        
        torch.cuda.synchronize()
        end = time.perf_counter()
        latencies.append((end - start) * 1000)  # Convert to ms
        
        if (i + 1) % 50 == 0:
            print(f"  ... {i+1}/{args.iterations} done")
    
    # GPU memory
    peak_memory_mb = torch.cuda.max_memory_allocated() / 1e6
    
    # Stats
    latencies = np.array(latencies)
    results = {
        "model": args.checkpoint,
        "batch_size": 1,
        "warmup_iterations": args.warmup,
        "benchmark_iterations": args.iterations,
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "p99_latency_ms": float(np.percentile(latencies, 99)),
        "min_latency_ms": float(np.min(latencies)),
        "max_latency_ms": float(np.max(latencies)),
        "std_latency_ms": float(np.std(latencies)),
        "peak_gpu_memory_mb": peak_memory_mb,
        "throughput_qps": 1000.0 / float(np.mean(latencies)),
    }
    
    print(f"\n{'='*50}")
    print(f"INFERENCE BENCHMARK RESULTS")
    print(f"{'='*50}")
    print(f"  Model:              {args.checkpoint}")
    print(f"  Mean Latency:       {results['mean_latency_ms']:.2f} ms")
    print(f"  Median Latency:     {results['median_latency_ms']:.2f} ms")
    print(f"  P95 Latency:        {results['p95_latency_ms']:.2f} ms")
    print(f"  P99 Latency:        {results['p99_latency_ms']:.2f} ms")
    print(f"  Peak GPU Memory:    {peak_memory_mb:.0f} MB")
    print(f"  Throughput:         {results['throughput_qps']:.2f} queries/sec")
    
    output_path = Path("results/benchmark_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="Qwen/Qwen-VL-Chat")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    benchmark(parser.parse_args())
```

---

## 16. Final Decision Framework

> Once the tables are filled, use these rules to make the final SIH problem selection decision. **Do not attempt to make this decision until the experiments are complete.**

### ✅ STRONG GO

- Base VLM successfully trains via LoRA without OOM on DGX Spark.
- RSVQA and CDVQA baselines learn to answer remote-sensing specific questions (accuracy > random chance).
- Optical and SAR data from BigEarthNet can be geometrically aligned and processed.
- Agent router correctly classifies >90% of the deterministic test queries.

### ⚠️ CONDITIONAL GO

- Single-image capabilities (VQA, Captioning) work flawlessly.
- Bi-temporal or Optical-SAR tasks struggle significantly (e.g., spatial concatenation fails to capture change).
- **Decision Action:** Select the problem only if the team has the theoretical knowledge to build specialized architectures (e.g., dual-encoders) post-selection.

### ❌ NO-GO

- DGX Spark memory cannot handle VLM fine-tuning even at Batch Size 1 with Gradient Checkpointing.
- The prescribed datasets lack the required annotations (e.g., CDVQA doesn't actually contain text answers for change).
- Models fail to converge on remote sensing data despite basic hyperparameter adjustments.
- Major multimodal requirements (SAR+Optical) are impossible to validate with the allowed dataset constraints.