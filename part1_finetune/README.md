# Part 1: Fine-tuning GPT-2 for Math Reasoning

This exercise guides you through fine-tuning a pre-trained model to enhance its math reasoning capabilities. We'll follow the workflow from the JetBrains PyCharm blog post.

## Task
Your goal is to fine-tune the `gpt2` model on a simple arithmetic dataset so it becomes better at solving math problems.

## Files
- `finetune_math.py`: A template script for the fine-tuning process.

## Steps
1. **Load the Dataset**: Use the `datasets` library to load a relevant dataset (e.g., `openai/gsm8k`).
2. **Preprocess the Data**: Tokenize the inputs and prepare the labels.
3. **Initialize the Model**: Load `gpt2` with a causal language modeling head.
4. **Configure Training**: Set up the `TrainingArguments` and `Trainer`.
5. **Fine-tune**: Run the training loop.
6. **Save**: Save the model locally as `./gpt2-math-finetuned`.

## Exercises
- **Complete the Script**: Fill in the `TODO` sections in `finetune_math.py`.
    - Implement `tokenize_function` to concatenate question and answer and return the tokenized output.
    - Initialize the `Trainer` with the model, arguments, and tokenized datasets.
- Experiment with different learning rates and batch sizes.
- Try using `gpt2-medium` or `gpt2-large` if your hardware allows.
