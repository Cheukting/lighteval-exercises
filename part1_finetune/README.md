# Part 1: Fine-tuning GPT-2 for Math Reasoning

This exercise guides you through fine-tuning a pre-trained model to enhance its math reasoning capabilities. We'll follow the workflow from the JetBrains PyCharm blog post.

## Task
Your goal is to fine-tune the `gpt2` model on a simple arithmetic dataset so it becomes better at solving math problems.

## Files
- `finetune_math.py`: A template script for the fine-tuning process.

## Steps
1. **Load the Model and Tokenizer**: Load `gpt2` with a causal language modeling head.
2. **Load the Dataset**: Use the `datasets` library to load a relevant dataset (e.g., `openai/gsm8k`).
3. **Preprocess the Data**: Implement a `tokenize_function` that concatenates questions and answers.
4. **Configure Training**: Set up the `TrainingArguments`.
5. **Initialize the Trainer**: Set up the `Trainer` with the model, arguments, and tokenized datasets.
6. **Start Training**: Run the training loop.
7. **Save**: Save the model and tokenizer locally.

## Exercises
- **Complete the Script**: Fill in the `TODO` sections in `finetune_math.py`.
    - Implement `tokenize_function` to concatenate question and answer (with a clear separator like `\n\nAnswer: ` and the EOS token) and return the tokenized output.
    - Initialize the `Trainer` with the model, arguments, and tokenized datasets. Remember to use `DataCollatorForLanguageModeling`.
- **(Advanced)** Mask the question part in the labels so the model only learns from the answers (use `-100` for tokens that shouldn't contribute to the loss).
- Experiment with different learning rates and batch sizes.
- Try using `gpt2-medium` or `gpt2-large` if your hardware allows.
