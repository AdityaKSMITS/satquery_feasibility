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
from transformers import AutoModelForImageTextToText, AutoProcessor
from torch.utils.data import DataLoader
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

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
    model = AutoModelForImageTextToText.from_pretrained(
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
            print(f"\n  GT: {gt_answer} | Pred: {pred_answer} | {'OK' if exact else 'MISS'}")

    # Report
    exact_acc = exact_matches / total * 100
    relaxed_acc = relaxed_matches / total * 100
    print(f"\n{'='*50}")
    print(f"VQA Evaluation - {args.dataset.upper()}")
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
