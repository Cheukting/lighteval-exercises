# LLM Fine-tuning and Evaluation Workshop

This workshop guides you through the process of fine-tuning a Large Language Model (LLM) and evaluating it using Hugging Face's `lighteval` framework.

![1.png](img/1.png)

[Link to slides](https://canva.link/lighteval-workshop)

## Setup

1. **Install Dependencies**:
   Ensure you have Python 3.10+ installed. Use the provided `pyproject.toml` to install dependencies.

   **Using `uv` (Recommended for Windows/macOS/Linux)**:
   ```bash
   uv sync
   ```

   **Using `pip`**:
   It is recommended to use a virtual environment.
   ```bash
   # Create and activate a virtual environment
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate

   pip install .
   ```

### Windows Setup Notes
If you are using Windows, we recommend using **WSL2** for the best experience. If you are running on native Windows:
- **Long Paths**: Ensure "Long Paths" are enabled in Windows settings or via Git Bash if you encounter path length errors.
- **PyTorch & CUDA**: If you have an NVIDIA GPU, you may need to install the CUDA-enabled version of PyTorch explicitly if the default installation only provides CPU support:
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  ```
- **Build Tools**: Some dependencies may require "Visual Studio Build Tools" (C++ build tools) installed on your system.

2. **Hugging Face Login** (Optional, for pushing to Hub):
   ```bash
   huggingface-cli login
   ```

## Structure

The workshop is divided into three parts, for each part there will be a short presentation and coding exercises (as follows):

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
- [Link to slides](https://canva.link/lighteval-workshop)

![16.png](img/16.png)

## Support this workshop

This workshop is created by Cheuk and is open source for everyone to use (under MIT license). Please consider sponsoring Cheuk's work via [GitHub Sponsor](https://github.com/sponsors/Cheukting).
