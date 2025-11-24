# DSPy Few-Shot Demo

This project demonstrates how to use [DSPy](https://github.com/stanfordnlp/dspy) to build a sarcasm detector and a polite translator using few-shot learning and Chain of Thought reasoning.

## Project Structure

- `main.py`: The main entry point. It configures the LM, defines training data, compiles the model, and runs a test.
- `signatures.py`: Contains the DSPy signatures, which define the input/output structure of the modules.
- `toolbox.py`: Contains the `AI_Toolbox` module, demonstrating how to group multiple DSPy tools.
- `utils.py`: Helper functions for environment authentication.

## Prerequisites

- Python 3.12+
- `uv` (for dependency management)
- An OpenAI API key (or compatible provider)

## Installation

1.  Clone the repository.
2.  Install dependencies using `uv`:

    ```bash
    uv sync
    ```

3.  Set up your environment variables (ensure `OPENAI_API_KEY` is set).

## Usage

Run the main script:

```bash
uv run main.py
```

This will:
1.  Configure the Language Model (GPT-5.1).
2.  Define a `SarcasmAnalysis` signature.
3.  Create a training set of few-shot examples.
4.  Compile (optimize) the program using `BootstrapFewShot`.
5.  Test the compiled program with a sample input.
6.  Save the optimized model to `sarcasm_detector_v1.json`.
7.  Demonstrate loading the model and using the `AI_Toolbox`.

## Key Concepts

-   **Signatures**: Declarative definitions of input/output behavior (e.g., `SarcasmAnalysis` in `signatures.py`).
-   **Modules**: Building blocks like `ChainOfThought` that use signatures.
-   **Optimizers**: Algorithms like `BootstrapFewShot` that automatically improve prompts and select examples.
