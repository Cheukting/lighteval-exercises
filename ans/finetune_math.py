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
    # Set padding side to right for CausalLM
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # 2. Load the GSM8K dataset (Math Word Problems)
    # Using 'main' split. For quicker training, use a smaller portion.
    dataset = load_dataset("openai/gsm8k", "main", split="train[:500]") # Reduced for workshop speed
    val_dataset = load_dataset("openai/gsm8k", "main", split="test[:100]")

    # 3. Preprocess data
    def tokenize_function(examples):
        # Concatenate question and answer for causal LM training.
        # It's better to add a separator between question and answer.
        # Use a single call to tokenizer to ensure it returns a consistent format.
        texts = [q + "\n\nAnswer: " + a + tokenizer.eos_token for q, a in zip(examples["question"], examples["answer"])]
        
        tokenized = tokenizer(texts, truncation=True, padding="max_length", max_length=256)
        
        # Now mask the labels for the question part
        labels = []
        for i, text in enumerate(texts):
            # Tokenize question part only to know its length
            question_part = examples["question"][i] + "\n\nAnswer: "
            tokenized_question = tokenizer(question_part, truncation=True, max_length=256)
            question_len = len(tokenized_question["input_ids"])
            
            full_ids = tokenized["input_ids"][i]
            # Create labels: -100 for question tokens and padding, actual ids for answer tokens
            # HF DataCollator handles padding tokens in labels by setting them to -100 if we do it here
            label = [-100] * question_len + full_ids[question_len:]
            
            # Also mask the padding tokens in labels
            # tokenizer.pad_token_id is what's used for padding in input_ids
            # We want to replace pad_token_id with -100 in labels
            label = [l if l != tokenizer.pad_token_id else -100 for l in label]
            
            labels.append(label)
            
        tokenized["labels"] = labels
        return tokenized

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["question", "answer"])
    tokenized_val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=["question", "answer"])

    # 4. Set up TrainingArguments
    training_args = TrainingArguments(
        output_dir="./gpt2-math-finetuned",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2, # Effectively batch size 8
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        learning_rate=2e-5,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        logging_dir="./logs",
        logging_steps=10,
        push_to_hub=False,
        report_to="none", # Disable W&B/etc
        load_best_model_at_end=True,
        metric_for_best_model="loss"
    )

    # 5. Initialize the Trainer
    # Initialize the Trainer with the model, arguments, and datasets
    # Remember to use DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        eval_dataset=tokenized_val_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    )

    # 6. Start training
    print("Starting training...")
    trainer.train()

    # 7. Save the model and tokenizer
    print("Saving model to ./gpt2-math-finetuned")
    trainer.save_model("./gpt2-math-finetuned")
    tokenizer.save_pretrained("./gpt2-math-finetuned")

if __name__ == "__main__":
    finetune()
