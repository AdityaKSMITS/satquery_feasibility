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
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from accelerate import Accelerator
import json
from datetime import datetime
import sys

# Ensure sibling `datasets` package resolves regardless of launch cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Import dataset classes
from datasets.rsvqa_dataset import RSVQADataset
from datasets.cdvqa_dataset import CDVQADataset
from datasets.vrsbench_caption_dataset import VRSBenchCaptionDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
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
    accelerator.print(f"Loading model: {args.model_name}")
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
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
            f"\nEpoch {epoch+1}: Train Loss = {avg_train_loss:.4f} | Val Loss = {avg_val_loss:.4f}\n"
        )

        train_log.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
        })

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            accelerator.print(f"Saving best model (val_loss={avg_val_loss:.4f})")
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.save_pretrained(save_dir / "best_model")
            processor.save_pretrained(save_dir / "best_model")

    # Save training log
    with open(save_dir / "training_log.json", "w") as f:
        json.dump(train_log, f, indent=2)

    accelerator.print(f"\nTraining complete. Best model saved to {save_dir / 'best_model'}")


if __name__ == "__main__":
    main()
