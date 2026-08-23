# llm-bench-lowend

Benchmarking small LLMs (1B-7B) on real constrained hardware.

Most "best local LLM" guides assume you have a GPU. This repo benchmarks whatever small open-weight models you have installed via [Ollama](https://ollama.com), so you know what actually runs before you download it.

The script automatically detects and benchmarks every model currently installed on your machine, no need to edit any code to add or remove models. Just `ollama pull` what you want tested and run it.

## Methodology

Each model is run against 18 fixed prompts split across three categories (6 each):

- **Coding** - function writing, debugging, SQL, regex explanation
- **Reasoning** - logic puzzles, math word problems, basic critical thinking
- **General** - writing, summarization, explanations

For each prompt, the script measures:

- **Tokens per second** (generation speed)
- **Peak RAM usage** during inference
- **Total response time**

Responses are capped at 300 tokens per generation to keep runtimes manageable across 90 total prompts (5 models × 18 prompts).

> **Note on scope:** this benchmark measures *speed* and *resource usage*, not response *quality*. A model ranking as "fastest" for a category is not necessarily giving the best answers.

## Running it yourself

```bash
# clone the repo
git clone https://github.com/kace6/llm-bench-lowend.git
cd llm-bench-lowend

# set up environment
python3 -m venv venv
source venv/bin/activate
pip install requests psutil tqdm

# make sure Ollama is running, then pull whichever models you want tested
# (the script auto-detects everything installed - pull as few or as many as you like)
ollama pull llama3.2:1b
ollama pull qwen2.5-coder:3b

# run the benchmark
python scripts/benchmark.py
```

Raw results are saved to `results/raw_results.json` after each run.

## Why this exists

Most benchmark content assumes hardware most students and hobbyists don't have. This is meant to be a practical, reproducible reference for "what actually runs well on a modest laptop", and a learning project in local AI infrastructure along the way.
