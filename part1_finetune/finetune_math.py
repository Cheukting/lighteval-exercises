import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

def finetune():
    # 1. Load the model and tokenizer
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # GPT-2 has no padding token, so we need to add one
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # 2. Load the GSM8K dataset (Math Word Problems)
    # Using 'main' split. For quicker training, use a smaller portion.
    dataset = load_dataset("openai/gsm8k", "main", split="train[:500]") # Reduced for workshop speed
    val_dataset = load_dataset("openai/gsm8k", "main", split="test[:100]")

    # 3. Preprocess data
    def tokenize_function(examples):
        # TODO: Implement the tokenization function
        # We concatenate question and answer for causal LM training
        # Use tokenizer(inputs, truncation=True, padding="max_length", max_length=256)
        pass

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["question", "answer"])
    tokenized_val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=["question", "answer"])

    # 4. Set up TrainingArguments
    training_args = TrainingArguments(
        output_dir="./gpt2-math-finetuned",
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=10,
        push_to_hub=False,
        report_to="none" # Disable W&B/etc
    )

    # 5. Initialize the Trainer
    # TODO: Initialize the Trainer with the model, arguments, and datasets
    # Remember to use DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = None

    # 6. Start training
    print("Starting training...")
    trainer.train()

    # 7. Save the model and tokenizer
    print("Saving model to ./gpt2-math-finetuned")
    trainer.save_model("./gpt2-math-finetuned")
    tokenizer.save_pretrained("./gpt2-math-finetuned")

if __name__ == "__main__":
    finetune()
