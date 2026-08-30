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

        print(f"RSVQA [{split}]: {len(self.samples)} QA pairs loaded")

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
