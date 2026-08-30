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
            print(f"Skipping {patch_name}: {e}")

    # Save metadata
    with open(out / "metadata.json", "w") as f:
        json.dump(records, f, indent=2)
    print(f"Preprocessed {len(records)} patches -> {output_dir}")


if __name__ == "__main__":
    preprocess_bigearthnet(
        s2_root="data/bigearthnet/BigEarthNet-S2-v1.0",
        s1_root="data/bigearthnet/BigEarthNet-S1-v1.0",
        output_dir="data/bigearthnet/processed",
        max_samples=1000  # Start with 1000 for feasibility
    )
