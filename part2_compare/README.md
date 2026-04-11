# Part 2: Compare Small LLMs with LightEval

In this exercise, you will use Hugging Face's `lighteval` library to compare two small language models on a reasoning task.

## Task
Your goal is to evaluate `gpt2` and `Qwen/Qwen2.5-0.5B` (or similar small Qwen model) on a logical reasoning task using the `lighteval` CLI.

## Requirements
- `lighteval` package (already in `pyproject.toml`).
- Internet connection to download models and datasets.

## Steps

1. **Explore the CLI**: Run `lighteval --help` to see available options.
2. **List Available Tasks**: See which tasks are built-in:
   ```bash
   lighteval --list-tasks
   ```
3. **Run Evaluation for GPT-2**:
   ```bash
   lighteval accelerate "model_name=gpt2,batch_size=10" "arc:easy" --output-dir ./results/gpt2
   ```
   *(Note: You can use `vllm` or `nanotron` if they are available and configured on your machine)*
4. **Run Evaluation for Qwen**:
   ```bash
   lighteval accelerate "model_name=Qwen/Qwen2.5-0.5B,batch_size=10" "arc:easy" --output-dir ./results/qwen
   ```
5. **Try LightEval in Python**:
   Besides using the CLI, you can also use `lighteval` directly in your Python scripts. This is useful for integrating evaluation into your training pipelines.
   Run the provided evaluation script:
   ```bash
   python evaluate_models.py --models gpt2 Qwen/Qwen2.5-0.5B --task arc:easy --output_dir ./results
   ```
   *(Note: You will need to complete the script first in the Exercise below)*
6. **Compare the Results**: Check the JSON output files in the `./results/` directory to compare accuracy and other metrics.

## Exercise

### 1. Complete the Python Script
Open `evaluate_models.py` and fill in the missing code to initialize and run the evaluation pipeline.
Look for the `TODO` comments in the script. You will need to:
- Initialize the `Pipeline` object with the correct configurations (`tasks`, `pipeline_parameters`, `evaluation_tracker`, `model_config`, and `env_config`).
- Call the `evaluate()` and `show_results()` methods.

Once completed, run the script to evaluate both models:
```bash
python evaluate_models.py --models gpt2 Qwen/Qwen2.5-0.5B --task arc:easy
```

### 2. Further Exploration
- Try a more difficult reasoning task like `logiqa`.
- Compare the models on a few-shot basis by changing the task name (e.g., `arc:easy|5` for 5-shot).
