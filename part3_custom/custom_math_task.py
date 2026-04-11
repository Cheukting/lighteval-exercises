import re
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
from lighteval.metrics.metrics import Metrics, SampleLevelMetric, MetricCategory, MetricUseCase

# 1. Custom Prompt Function
def math_prompt(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=f"Question: {line['question']}\nAnswer:",
        choices=[line['answer']],
        gold_index=0,
        instruction="Solve the following math problem and provide the numerical answer."
    )

# 2. Custom Metric
def exact_match_math(predictions, formatted_doc, **kwargs):
    # TODO: Implement a simple metric that checks if the correct answer appears in the prediction
    # 1. Get the first prediction from the predictions list and strip it
    # 2. Get the target answer from the formatted_doc.choices list and strip it
    # 3. Return 1.0 if the target is in the prediction, else return 0.0
    pass

# TODO: Define the custom metric configuration
# Use SampleLevelMetric with the following parameters:
# - metric_name: "math_exact_match"
# - sample_level_fn: exact_match_math
# - category: MetricCategory.ACCURACY
# - use_case: MetricUseCase.MATH
# - higher_is_better: True
custom_math_metric = None

# 3. Task Configuration
# TODO: Define the custom task configuration using LightevalTaskConfig
# Parameters:
# - name: "math_task"
# - prompt_function: math_prompt
# - suite: ["custom"]
# - hf_repo: "openai/gsm8k"
# - hf_subset: "main"
# - hf_avail_splits: ["test"]
# - evaluation_splits: ["test"]
# - few_shot_split: "test"
# - few_shot_num: 0
# - metric: [custom_math_metric]
# - generation_size: 64
# - stop_sequence: ["\n"]
task_config = None

# Define the tasks for LightEval to discover
TASKS_TABLE = [task_config]

if __name__ == "__main__":
    print("This file is meant to be used with the lighteval --custom-tasks flag.")
