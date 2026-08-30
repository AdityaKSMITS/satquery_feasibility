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

        print(f"CDVQA [{split}]: {len(self.qa_data)} QA pairs loaded")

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
