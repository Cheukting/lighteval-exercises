# Part 3: Custom Task and Metric with LightEval

In this exercise, you will create a custom task and metric within the `lighteval` framework to evaluate the math reasoning of your fine-tuned model.

## Task
You will create a custom evaluation task for a subset of the math dataset and define a metric that checks for a specific numerical answer.

## Files
- `custom_math_task.py`: This script defines the custom task and metric.

## Steps

1. **Define the Metric**:
   In `custom_math_task.py`, implement the `exact_match_math` function and define `custom_math_metric` using `SampleLevelMetric`.
2. **Define the Task**:
   In `custom_math_task.py`, use `LightevalTaskConfig` to define a new task called `math_task` that uses your custom metric.
3. **Run the Custom Evaluation**:
   Compare the base `gpt2` and your fine-tuned model (`./gpt2-math-finetuned` from Part 1).
   ```bash
   lighteval accelerate "model_name=gpt2,batch_size=10" --custom-tasks custom_math_task.py "custom|math_task|0"
   lighteval accelerate "model_name=./gpt2-math-finetuned,batch_size=10" --custom-tasks custom_math_task.py "custom|math_task|0"
   ```

## Exercise
In this exercise, you will implement a custom evaluation task for math reasoning.

1. **Implement `exact_match_math`**:
   Complete the function in `custom_math_task.py` to check if the model's prediction contains the correct numerical answer.
   - Extract the first prediction from the `predictions` list.
   - Extract the correct answer from `formatted_doc.choices`.
   - Return `1.0` if the target is found in the prediction, otherwise return `0.0`.

2. **Configure `custom_math_metric`**:
   Define the `SampleLevelMetric` configuration. Use the provided TODO comments for parameters like `metric_name`, `category`, and `use_case`.

3. **Configure `task_config`**:
   Use `LightevalTaskConfig` to set up the `math_task`. You will need to specify the Hugging Face dataset (`openai/gsm8k`), the prompt function, and the metric you just defined.

4. **Verify Your Implementation**:
   Run the evaluation commands listed in step 3 of the "Steps" section. If correctly implemented, you should see results for the `math_task`.
