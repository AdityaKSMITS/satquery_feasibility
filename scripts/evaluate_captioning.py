"""
Evaluate captioning on VRSBench using BLEU score.
Usage:
  python scripts/evaluate_captioning.py --checkpoint checkpoints/vrsbench_captioning/best_model
"""
import argparse
import json
import torch
from pathlib import Path
from transformers import AutoModelForImageTextToText, AutoProcessor
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets.vrsbench_caption_dataset import VRSBenchCaptionDataset
import evaluate


def run_eval(args):
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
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
    print(f"Captioning Evaluation - VRSBench")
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
