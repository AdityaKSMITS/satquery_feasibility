"""
Agentic query-to-tool routing proof-of-concept.
Uses Llama-3-8B-Instruct (or any instruction-tuned LLM) with zero-shot prompting.

Usage:
  python scripts/agent_router.py
  python scripts/agent_router.py --model Qwen/Qwen2.5-7B-Instruct
"""
import argparse
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

SYSTEM_PROMPT = """You are a satellite image analysis router. Given a user query, you must select EXACTLY ONE task from the following tools:

1. SINGLE_IMAGE_VQA — Answer questions about a single satellite image (land cover, objects, counts, presence/absence).
2. CHANGE_VQA — Answer questions about changes between two satellite images taken at different times.
3. CAPTIONING — Generate a detailed text description of a single satellite image.
4. OPTICAL_SAR — Analyze a region using both optical (RGB) and SAR (radar) imagery for cross-modal insights.

Respond with ONLY a JSON object in this exact format:
{"task": "<TASK_NAME>", "reasoning": "<one sentence explanation>"}

Do not include any other text."""

TEST_QUERIES = [
    "What is the main land cover in this image?",
    "Describe this scene in detail.",
    "What changed between these two satellite images?",
    "Use the optical and SAR images to analyze the region.",
    "How many buildings are visible?",
    "Is there water present in this satellite photo?",
    "Compare the before and after images of this urban area.",
    "Generate a caption for this remote sensing image.",
    "What differences can you observe between the two time periods?",
    "Analyze the radar and optical data for vegetation patterns.",
    "What type of agriculture is shown here?",
    "Describe the land use changes visible in these temporal images.",
    "Provide a summary description of what this satellite captures.",
    "What is the dominant feature in this SAR image compared to optical?",
    "Count the number of roads in this image.",
    "Has deforestation occurred between these two dates?",
    "Give a detailed caption of this aerial photograph.",
    "What can be inferred by combining radar and optical views?",
    "Are there any new constructions visible in the second image?",
    "What is the overall scene depicted in this satellite image?",
]

EXPECTED_TASKS = [
    "SINGLE_IMAGE_VQA", "CAPTIONING", "CHANGE_VQA", "OPTICAL_SAR",
    "SINGLE_IMAGE_VQA", "SINGLE_IMAGE_VQA", "CHANGE_VQA", "CAPTIONING",
    "CHANGE_VQA", "OPTICAL_SAR", "SINGLE_IMAGE_VQA", "CHANGE_VQA",
    "CAPTIONING", "OPTICAL_SAR", "SINGLE_IMAGE_VQA", "CHANGE_VQA",
    "CAPTIONING", "OPTICAL_SAR", "CHANGE_VQA", "SINGLE_IMAGE_VQA",
]


def route_query(model, tokenizer, query: str) -> dict:
    """Send a query through the router and parse the JSON response."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]

    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.1,
            do_sample=False,
        )

    response = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    # Parse JSON from response
    try:
        # Try to extract JSON from the response
        json_start = response.find("{")
        json_end = response.rfind("}") + 1
        if json_start != -1 and json_end > json_start:
            result = json.loads(response[json_start:json_end])
            return result
    except json.JSONDecodeError:
        pass

    return {"task": "PARSE_ERROR", "reasoning": f"Could not parse: {response[:100]}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    args = parser.parse_args()

    print(f"Loading router model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    # Run all test queries
    correct = 0
    total = len(TEST_QUERIES)
    results = []

    print(f"\n{'='*80}")
    print(f"AGENT ROUTING TEST - {total} Queries")
    print(f"{'='*80}")

    for i, (query, expected) in enumerate(zip(TEST_QUERIES, EXPECTED_TASKS)):
        result = route_query(model, tokenizer, query)
        predicted = result.get("task", "UNKNOWN")
        is_correct = predicted == expected
        correct += int(is_correct)

        status = "OK" if is_correct else "MISS"
        print(f"  {status} [{i+1:02d}] Q: \"{query[:60]}...\"")
        print(f"       Expected: {expected} | Predicted: {predicted}")

        results.append({
            "query": query,
            "expected_task": expected,
            "predicted_task": predicted,
            "correct": is_correct,
            "reasoning": result.get("reasoning", ""),
        })

    accuracy = correct / total * 100
    print(f"\n{'='*80}")
    print(f"  Routing Accuracy: {accuracy:.1f}% ({correct}/{total})")
    print(f"  Verdict: {'PASS (>90%)' if accuracy >= 90 else 'NEEDS IMPROVEMENT' if accuracy >= 70 else 'FAIL'}")
    print(f"{'='*80}")

    # Save results
    output_path = Path("results/agent/routing_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"accuracy": accuracy, "correct": correct, "total": total, "results": results}, f, indent=2)
    print(f"  Results saved to {output_path}")


if __name__ == "__main__":
    main()
