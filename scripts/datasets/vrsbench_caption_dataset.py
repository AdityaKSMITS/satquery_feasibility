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

        print(f"VRSBench Captioning [{split}]: {len(self.samples)} samples loaded")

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
