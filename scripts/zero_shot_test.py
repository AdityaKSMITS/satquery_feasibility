"""Quick zero-shot inference test on a single RSVQA image."""
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
from pathlib import Path
import glob


def run_zero_shot(model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct", image_dir: str = "data/rsvqa/hr/Images"):
    print(f"Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Find first available image
    images = glob.glob(f"{image_dir}/*.*")
    if not images:
        print(f"No images found in {image_dir}")
        return

    image = Image.open(images[0]).convert("RGB")
    print(f"Using image: {images[0]}")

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

    print("\nZero-shot test complete. Check if answers are RS-relevant or generic hallucinations.")


if __name__ == "__main__":
    run_zero_shot()
