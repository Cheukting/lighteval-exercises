import argparse
import os
from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.transformers.transformers_model import TransformersModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters


def evaluate_models(model_names: list[str], task_name: str, base_output_dir: str):
    """
    Evaluates multiple models on a specific task using the LightEval Python API.
    """
    for model_name in model_names:
        # 1. Track the evaluation results
        output_dir = os.path.join(base_output_dir, model_name.replace("/", "_"))
        os.makedirs(output_dir, exist_ok=True)
        
        tracker = EvaluationTracker(
            output_dir=output_dir,
            save_details=True,
        )

        # 2. Configure the pipeline parameters
        pipeline_params = PipelineParameters(
            launcher_type=ParallelismManager.ACCELERATE,
            max_samples=10,  # Limit samples for quick exercise
        )

        # 3. Model configuration
        # Use TransformersModelConfig for Hugging Face models
        model_config = TransformersModelConfig(
            model_name=model_name,
            batch_size=10,
        )

        # 4. Create and run the pipeline
        # Initialize the Pipeline object with the necessary configurations
        # Hint: You'll need tasks, pipeline_parameters, evaluation_tracker, and model_config
        pipeline = Pipeline(
            tasks=task_name,
            pipeline_parameters=pipeline_params,
            evaluation_tracker=tracker,
            model_config=model_config,
        )
        
        # Run the evaluation and show results
        # Hint: Use the evaluate() and show_results() methods of the pipeline
        pipeline.evaluate()
        pipeline.show_results()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LightEval Evaluation Script")
    parser.add_argument("--models", type=str, nargs="+", default=["gpt2", "Qwen/Qwen2.5-0.5B"], help="Model names")
    parser.add_argument("--task", type=str, default="arc:easy", help="Task name (e.g., arc:easy, logiqa)")
    parser.add_argument("--output_dir", type=str, default="./results", help="Base directory to save results")

    args = parser.parse_args()

    evaluate_models(args.models, args.task, args.output_dir)
