# Pulling All Data — SatQuery AI Feasibility

This doc describes exactly how to pull the **four locked datasets** (BigEarthNet, VRSBench, RSVQA, CDVQA) into `data/`, what layout to expect, and how to verify completeness.

> [!IMPORTANT]
> **Dataset lock:** Only these four datasets are allowed (SIH 2026 constraint). No external/synthetic data.

## 0. Prerequisites

```bash
pip install -r requirements.txt
# Needed for downloads / integrity:
pip install wget unzip tarfile pandas   # tar / unzip already on most systems
```

Disk budget (measured after a full pull on this machine):

| Dataset | Path | Size on disk |
|---------|------|--------------|
| BigEarthNet (S1 + S2) | `data/bigearthnet/` | ~3.9 GB (S1 parquet/reference, S2 RGB) |
| VRSBench | `data/vrsbench/` | ~11 GB (includes `Images_val.zip`, annotation zips) |
| RSVQA | `data/rsvqa/` | ~450 MB (loosened `.tif` patch set + QA jsons) |
| CDVQA (webdataset) | `data/cdvqa/` | ~9–12 GB (train/val/test/test2 `.tar` shards) |
| **Total** | | **~25 GB** |

## 1. Target layout

```
data/
├── .gitkeep
├── bigearthnet/
│   ├── s1/                      # Sentinel-1 SAR
│   │   ├── metadata.parquet
│   │   ├── metadata_for_patches_with_snow_cloud_or_shadow.parquet
│   │   └── Reference_Maps.tar.zst
│   └── s2/                      # Sentinel-2 optical
│       ├── README.md
│       └── s2-rgb/              # 64x64 RGB patch tiles
├── vrsbench/
│   ├── VRSBench_train.json
│   ├── VRSBench_EVAL_Cap.json
│   ├── VRSBench_EVAL_vqa.json
│   ├── VRSBench_EVAL_referring.json
│   ├── Annotations_train.zip
│   ├── Annotations_val.zip
│   ├── Images_val.zip
│   └── fig_example.png
├── rsvqa/
│   ├── *.tif                    # 1000+ HR patch images (flattened)
│   ├── Questions/{train,val,test}.json
│   └── Answers/{train,val,test}.json
└── cdvqa/
    ├── manifest.json            # webdataset manifest (splits, shards, member layout)
    ├── train/train-*.tar        # 660 shards × 100 samples (65,967 total)
    ├── val/val-*.tar            # 165 shards (16,441)
    ├── test/test-*.tar          # 397 shards (39,686)
    └── test2/test2-*.tar        # 311 shards (31,036)
```

Notes on formats:
- **CDVQA** ships as a *webdataset*: each `.tar` shard holds `<key>.0.img` (T1), `<key>.1.img` (T2), `<key>.json` (question + numeric answer) per sample. See `data/cdvqa/manifest.json` for the full split/shard map.
- **RSVQA** in this repo is the flattened HR image set alongside the QA jsons; the dataset class (`scripts/datasets/rsvqa_dataset.py`) reads `Images/` + `Questions/` + `Answers/`, so re-zip or symlink if your pull produces the canonical `hr/` layout.
- **BigEarthNet** is only the S1 metadata + S2 RGB patch subset needed for the optical-SAR PoC; the full 590k-patch archive is not required for this feasibility run.

## 2. Per-dataset pull commands

### 2.1 BigEarthNet (optical-SAR fusion PoC)

```bash
mkdir -p data/bigearthnet/s1 data/bigearthnet/s2
cd data/bigearthnet/s1
wget https://bigearth.net/downloads/BigEarthNet-S1-v1.0.tar.gz
tar -xzf BigEarthNet-S1-v1.0.tar.gz          # keep metadata.parquet + Reference_Maps

cd ../s2
wget https://bigearth.net/downloads/BigEarthNet-S2-v1.0.tar.gz
tar -xzf BigEarthNet-S2-v1.0.tar.gz          # keep s2-rgb patches + README.md
```

### 2.2 VRSBench (captioning / referring / VQA)

```bash
mkdir -p data/vrsbench && cd data/vrsbench
# Preferred: Hugging Face dataset drop
pip install -q "huggingface_hub[cli]"
huggingface-cli download <org>/VRSBench --local-dir .
# Fallback: github mirror
# git clone https://github.com/lx709/VRSBench.git .
```

Expected files after pull: `VRSBench_train.json`, `VRSBench_EVAL_{Cap,vqa,referring}.json`, `Annotations_{train,val}.zip`, `Images_val.zip`.

### 2.3 RSVQA (single-image visual QA)

```bash
mkdir -p data/rsvqa && cd data/rsvqa
wget https://zenodo.org/records/6344334/files/RSVQA_HR.zip
unzip -q RSVQA_HR.zip                          # produces HR HR/{Images,Questions,Answers}
# Flatten images into data/rsvqa/ to match the expected layout:
cp HR/Images/*.tif . 2>/dev/null || true
```

### 2.4 CDVQA (bi-temporal change VQA, webdataset)

```bash
mkdir -p data/cdvqa && cd data/cdvqa
pip install -q webdataset hf_transfer
python - <<'PY'
import webdataset as wds, urllib.request, pathlib
# Pull from the official webdataset release (train/val/test/test2)
# Replace BASE with the verified upstream bucket/record used in the original pull.
BASE = "https://huggingface.co/datasets/your-org/CDVQA-webdataset/resolve/main"
for split, n in [("train", 660), ("val", 165)]:
    for i in range(n):
        shard = f"{split}/{split}-{i:05d}.tar"
        p = pathlib.Path(shard); p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > 0:
            continue
        print("downloading", shard); urllib.request.urlretrieve(BASE+"/"+shard, p)
PY
```

Alternatively, if you already have `manifest.json` in the split folders (as in this repo, `data/cdvqa/manifest.json`), the manifest lists every shard path — fetch the `shard_files` list straight from it:

```python
import json, pathlib, urllib.request
m = json.load(open("data/cdvqa/manifest.json"))
for split, info in m["splits"].items():
    for sf in info["shard_files"]:
        p = pathlib.Path("data/cdvqa") / sf
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > 0: continue
        print(">>", sf); urllib.request.urlretrieve(BASE + "/" + sf, p)
```

### 2.5 One-shot pull (all four)

```bash
bash run_feasibility.sh pull   # wrapper recommended: runs sections 2.1-2.4 in order,
                               # then runs scripts/verify_datasets.py
```

## 3. Verify

After pulling everything:

```bash
python scripts/verify_datasets.py
```

Expected ✅ output (minimum thresholds, from the embedded checker in `docs/playbook.md`):

```
✅ RSVQA-HR      : >= 100 image files
✅ VRSBench      : >= 50 files
✅ CDVQA         : >= 50 shards  (full pull = 660+165+397+311 = 1533 tars)
✅ BigEarthNet-S2: >= 1000 patch dirs
✅ BigEarthNet-S1: >= 1000 files
```

## 4. Intentionally NOT pulled (per playbook §14)

- Hidden ISRO/SAC Cartosat-2S + RISAT evaluation sets
- Full 590k-patch BigEarthNet archive — only the S1 metadata + S2 RGB subset needed for the optical-SAR PoC
- Any third-party RS VLM weights beyond the two Qwen2.5 models in `models/`

## 5. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `wget` 404 on a BigEarthNet tar | URL rotated | Check https://bigearth.net for current release |
| CDVQA `val/val-00000.tar` is 0 bytes | Interrupted download | Delete and re-fetch that shard (manifest loop above is idempotent) |
| RSVQA `Questions/` not found after unzip | Zip extracted with different top dirs | `mv HR/Questions . && mv HR/Answers .` and `cp HR/Images/*.tif .` |
| Disk 100% during pull | 25 GB + models ≈ 34 GB total | Clear `.venv/`, `wandb/`, or pull CDVQA in 1-day batches |
