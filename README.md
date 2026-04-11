# LLM Fine-tuning and Evaluation Workshop

This workshop guides you through the process of fine-tuning a Large Language Model (LLM) and evaluating it using Hugging Face's `lighteval` framework.

## Setup

1. **Install Dependencies**:
   Ensure you have Python 3.10+ installed. Use the provided `pyproject.toml` to install dependencies.

   Using `pip`:
   ```bash
   pip install .
   ```

   Using `uv`:
   ```bash
   uv sync
   ```

2. **Hugging Face Login** (Optional, for pushing to Hub):
   ```bash
   huggingface-cli login
   ```

## Structure

The workshop is divided into three parts:

### Part 1: Fine-tuning GPT-2 for Math Reasoning
Located in `part1_finetune/`.
In this part, you will:
- Load a pre-trained GPT-2 model.
- Prepare a math dataset (e.g., simple arithmetic or GSM8K).
- Fine-tune the model using the Hugging Face `Trainer` API.
- Save your fine-tuned model for evaluation.

### Part 2: Model Comparison with LightEval
Located in `part2_compare/`.
In this part, you will:
- Use `lighteval` to compare two small models (e.g., GPT-2 and Qwen).
- Evaluate them on a standard reasoning task.

### Part 3: Custom Tasks and Metrics
Located in `part3_custom/`.
In this part, you will:
- Create a custom task and metric within the `lighteval` framework.
- Evaluate the math reasoning capabilities of your fine-tuned model from Part 1 compared to the original base model.

## Resources
- [Fine-Tuning and Deploying GPT Models Using Hugging Face Transformers](https://blog.jetbrains.com/pycharm/2025/08/fine-tuning-and-deploying-gpt-models-using-hugging-face-transformers/)
- [LightEval Documentation](https://huggingface.co/docs/lighteval)
