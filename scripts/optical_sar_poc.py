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

        print(f"BigEarthNet [{mode}]: {len(self.metadata)} patches, {self.num_classes} classes")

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
    print(f"  Verdict: {'SAR adds value' if delta > 0.01 else 'SAR benefit inconclusive'}")

    # Save results
    results = {"rgb_f1": f1_rgb, "fused_f1": f1_fused, "delta": delta}
    output_path = Path("results/optical_sar/poc_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {output_path}")
