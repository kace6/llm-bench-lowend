import requests
import time
import json
import psutil
from collections import defaultdict
from tqdm import tqdm

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"

PROMPTS = {
    "coding": [
        "Write a Python function to check if a string is a palindrome.",
        "Fix this code: def add(a, b): return a - b",
        "Write a SQL query to find the second-highest salary in an employees table.",
        "Explain what this regex does: ^(?=.*[A-Z])(?=.*\\d).{8,}$",
        "Write a function to reverse a linked list in Python.",
        "What's wrong with this code: for i in range(len(arr)): if arr[i] == arr[i+1]: print('dup')",
    ],
    "reasoning": [
        "If a train leaves at 3pm going 60mph and another leaves at 4pm going 90mph on the same route, when does the second train catch up?",
        "A farmer has 17 sheep, all but 9 die. How many are left?",
        "Explain why the sky appears blue, in 3 sentences.",
        "Is this argument valid: All birds can fly. Penguins are birds. Therefore penguins can fly?",
        "You have 3 boxes, one contains only apples, one only oranges, one mixed - but all labels are wrong. You pick one fruit from one box. How do you label all boxes correctly?",
        "What's the next number in this sequence: 2, 6, 12, 20, 30, ?",
    ],
    "general": [
        "Write a 3-sentence product description for a reusable water bottle.",
        "Summarize the plot of Romeo and Juliet in 2 sentences.",
        "What's the difference between 'affect' and 'effect'? Give an example of each.",
        "Write a polite email declining a meeting invite.",
        "Explain photosynthesis to a 10-year-old.",
        "What are 3 tips for better sleep?",
    ],
}


def get_installed_models():
    response = requests.get(OLLAMA_TAGS_URL)
    data = response.json()
    return [m["name"] for m in data.get("models", [])]


def get_ollama_ram_mb():
    for proc in psutil.process_iter(['name', 'memory_info']):
        if proc.info['name'] == 'ollama':
            return proc.info['memory_info'].rss / (1024 * 1024)
    return None


def run_prompt(model, prompt):
    start = time.time()
    response = requests.post(OLLAMA_URL, json={
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 300  # caps generation length to keep runs manageable
        }
    })
    end = time.time()

    data = response.json()
    eval_count = data.get("eval_count", 0)
    eval_duration = data.get("eval_duration", 1) / 1e9  # ns to sec

    tokens_per_sec = eval_count / eval_duration if eval_duration > 0 else 0
    ram_mb = get_ollama_ram_mb()

    return {
        "prompt": prompt,
        "response": data.get("response", ""),
        "total_time_sec": round(end - start, 2),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "ram_mb": round(ram_mb, 1) if ram_mb else None,
    }


def print_summary(results):
    model_stats = defaultdict(lambda: {"tokens_per_sec": [], "ram_mb": []})
    category_stats = defaultdict(lambda: defaultdict(list))  # category -> model -> tok/s list

    for r in results:
        model_stats[r["model"]]["tokens_per_sec"].append(r["tokens_per_sec"])
        if r["ram_mb"]:
            model_stats[r["model"]]["ram_mb"].append(r["ram_mb"])
        category_stats[r["category"]][r["model"]].append(r["tokens_per_sec"])

    # Original overall summary table
    print(f"\n{'Model':<20} {'Avg tok/s':<12} {'Peak RAM (MB)':<15}")
    print("-" * 47)
    for model, stats in model_stats.items():
        avg_tps = sum(stats["tokens_per_sec"]) / len(stats["tokens_per_sec"])
        peak_ram = max(stats["ram_mb"]) if stats["ram_mb"] else 0
        print(f"{model:<20} {avg_tps:<12.2f} {peak_ram:<15.1f}")

    # New: category-level speed suggestion
    print(f"\nSuggested fastest model per category (by tokens/sec)")
    print("-" * 47)
    for category, model_speeds in category_stats.items():
        avg_by_model = {
            model: sum(speeds) / len(speeds)
            for model, speeds in model_speeds.items()
        }
        fastest = max(avg_by_model, key=avg_by_model.get)
        print(f"{category:<12} -> {fastest} ({avg_by_model[fastest]:.2f} tok/s)")

    print("\nNote: this ranks by SPEED only. Quality scoring is a separate")
    print("(planned) phase - a fast wrong answer isn't a 'better' answer.")


def main():
    results = []

    MODELS = get_installed_models()

    if not MODELS:
        print("No models found. Pull at least one model with 'ollama pull <model>' first.")
        return

    print(f"Found {len(MODELS)} installed model(s): {', '.join(MODELS)}\n")

    all_tasks = [
        (model, category, prompt)
        for model in MODELS
        for category, prompts in PROMPTS.items()
        for prompt in prompts
    ]

    print(f"Running {len(all_tasks)} prompts across {len(MODELS)} models...\n")

    bar_format = "{l_bar}{bar}| {n_fmt}/{total_fmt} | Time Spent: {elapsed} | Remaining: {remaining}"

    with tqdm(
        total=len(all_tasks),
        desc="Benchmarking",
        unit="prompt",
        bar_format=bar_format,
    ) as pbar:
        for model, category, prompt in all_tasks:
            pbar.set_description(f"Benchmarking [{model}]")
            result = run_prompt(model, prompt)
            result["model"] = model
            result["category"] = category
            results.append(result)
            pbar.update(1)

    with open("results/raw_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print_summary(results)


if __name__ == "__main__":
    main()
