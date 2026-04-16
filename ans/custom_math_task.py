import re
import numpy as np
from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.metrics.metrics import SampleLevelMetric
from lighteval.models.model_output import ModelResponse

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
class MathExactMatch(SampleLevelComputation):
    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> float:
        # Implement a simple metric that checks if the correct answer appears in the prediction
        # 1. Get the first prediction from the model_response.final_text list and strip it
        # 2. Get the target answer from the doc.choices list and strip it
        # 3. Return 1.0 if the target is in the prediction, else return 0.0
        prediction = model_response.final_text[0].strip()
        target = doc.choices[0].strip()
        return 1.0 if target in prediction else 0.0

# Define the custom metric configuration
# Use SampleLevelMetric with the following parameters:
# - metric_name: "math_exact_match"
# - sample_level_fn: MathExactMatch()
# - category: SamplingMethod.GENERATIVE
# - corpus_level_fn: np.mean
# - higher_is_better: True
custom_math_metric = SampleLevelMetric(
    metric_name="math_exact_match",
    sample_level_fn=MathExactMatch(),
    category=SamplingMethod.GENERATIVE,
    corpus_level_fn=np.mean,
    higher_is_better=True
)

# 3. Task Configuration
# Define the custom task configuration using LightevalTaskConfig
# Parameters:
# - name: "math_task"
# - prompt_function: math_prompt
# - hf_repo: "openai/gsm8k"
# - hf_subset: "main"
# - hf_avail_splits: ["test"]
# - evaluation_splits: ["test"]
# - few_shots_split: "test"
# - num_fewshots: 0
# - metrics: [custom_math_metric]
# - generation_size: 64
# - stop_sequence: ["\n"]
task_config = LightevalTaskConfig(
    name="math_task",
    prompt_function=math_prompt,
    hf_repo="openai/gsm8k",
    hf_subset="main",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split="test",
    num_fewshots=0,
    metrics=[custom_math_metric],
    generation_size=64,
    stop_sequence=["\n"]
)

# Define the tasks for LightEval to discover
TASKS_TABLE = [task_config]

if __name__ == "__main__":
    print("This file is meant to be used with the lighteval --custom-tasks flag.")
