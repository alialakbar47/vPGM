# vPGM: Verbalized Probabilistic Graphical Modeling

A Python implementation of the vPGM framework as described in the paper ["Verbalized Probabilistic Graphical Modeling"](https://arxiv.org/abs/2406.05516v3).

## Overview

vPGM is a framework that uses Large Language Models (LLMs) to simulate a complete Probabilistic Graphical Model (PGM) process in natural language. Instead of building explicit numerical graph structures, it orchestrates a sequence of LLM calls to perform:

1. **Graphical Structure Discovery**: Defining latent variables and their dependencies
2. **Prompting-Based Inference**: Constructing inference prompts for probabilistic reasoning
3. **Prediction Under Uncertainty**: Sampling multiple inference runs and averaging results

The framework also includes **BayesVPGM**, an extension that learns calibration hyperparameters for improved prediction accuracy.

## Features

- 🧠 **LLM-based PGM simulation** using natural language reasoning
- 🤖 **Multi-provider support** - Works with OpenAI GPT and Google Gemini
- 📊 **Probabilistic predictions** with uncertainty quantification
- 🎯 **BayesVPGM calibration** for improved accuracy
- 🔄 **Multiple sampling** for robust predictions
- 🛠️ **Easy-to-use API** with comprehensive examples
- 🔌 **Auto-detection** of available API providers

## Installation

### Prerequisites

- Python 3.8 or higher
- API key for at least one provider:
  - **OpenAI API key** (for GPT models), OR
  - **Google Gemini API key** (for Gemini models), OR
  - Both (for comparison and flexibility)

### Setup

1. Clone or download this repository:

```bash
cd PGM_Project_vPGM
```

2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Set up your API key as an environment variable:

**For OpenAI (Windows PowerShell):**

```powershell
$env:OPENAI_API_KEY="your-openai-api-key-here"
```

**For Google Gemini (Windows PowerShell):**

```powershell
$env:GEMINI_API_KEY="your-gemini-api-key-here"
```

**Linux/Mac:**

```bash
# OpenAI
export OPENAI_API_KEY="your-api-key-here"

# Gemini
export GEMINI_API_KEY="your-api-key-here"
```

**Using .env file (recommended):**

```bash
# Copy the example file
cp .env.example .env

# Edit .env and add your API key(s):
# OPENAI_API_KEY=your-openai-key
# GEMINI_API_KEY=your-gemini-key
```

### Get Your API Keys

- **OpenAI**: https://platform.openai.com/api-keys
- **Google Gemini**: https://ai.google.dev/

## Quick Start

### Basic vPGM Usage (Auto-detection)

The system automatically detects which provider to use based on available API keys:

```python
from vpgm_system import VPGM_System

# Initialize the system (auto-detects OpenAI or Gemini)
vpgm = VPGM_System(temperature=0.2)

# Stage 1: Discover PGM structure
vpgm.discover_structure(
    task_description="Systematically determine the most probable answer for a science question.",
    context="Scientific reasoning and problem solving.",
    input_output_pairs="Example input-output pairs...",
    constraints="Use at most 4 latent variables."
)

# Stage 2: Make predictions
question = "Which solution has a higher concentration of pink particles?"
options = ["Solution A", "Solution B", "Neither; their concentrations are the same"]
context_data = "Solution A: 8 particles in 100mL. Solution B: 12 particles in 100mL."

final_probs, categorical_preds = vpgm.predict(
    question=question,
    options=options,
    context_data=context_data,
    num_samples=3
)

print("Probability Distribution:")
for option, prob in final_probs.items():
    print(f"  {option}: {prob:.4f}")
```

### Using Specific Providers

**OpenAI GPT:**

```python
vpgm = VPGM_System(
    provider="openai",
    discovery_model="gpt-4-turbo",
    inference_model="gpt-3.5-turbo-1106",
    temperature=0.2
)
```

**Google Gemini:**

```python
vpgm = VPGM_System(
    provider="gemini",
    discovery_model="gemini-1.5-pro",
    inference_model="gemini-1.5-flash",
    temperature=0.2
)
```

    num_samples=3

)

print("Probability Distribution:")
for option, prob in final_probs.items():
print(f" {option}: {prob:.4f}")

````

### BayesVPGM with Calibration

```python
# Prepare development data (from your dev set)
# Format: (initial_probs, sample_counts, true_label_index)
dev_data = [
    ([0.2, 0.5, 0.3], [1, 2, 0], 1),  # Example 1
    ([0.6, 0.3, 0.1], [3, 0, 0], 0),  # Example 2
    # ... more examples
]

# Train BayesVPGM
optimal_lambda = vpgm.train_bayes_vpgm(dev_data, beta=1.0)

# Make calibrated predictions
calibrated_probs = vpgm.predict_bayes_vpgm(
    question=question,
    options=options,
    context_data=context_data,
    num_samples=3
)
````

## Usage Examples

The `main.py` file contains three comprehensive examples:

1. **Example 1: Basic vPGM** - Standard usage without calibration
2. **Example 2: BayesVPGM** - Using calibration for improved accuracy
3. **Example 3: Comparison** - Side-by-side comparison of both methods

To run an example, edit `main.py` and uncomment the desired example function:

```python
# In main.py
if __name__ == "__main__":
    # Uncomment one of these:
    example_basic_vpgm()
    # example_bayes_vpgm()
    # example_comparison()
```

Then run:

```bash
python main.py
```

## API Reference

### VPGM_System Class

#### Initialization

```python
VPGM_System(
    discovery_model="gpt-4-turbo",        # Model for structure discovery
    inference_model="gpt-3.5-turbo-1106", # Model for inference
    temperature=0.2,                      # Temperature for LLM calls
    provider="auto"                       # "auto", "openai", or "gemini"
)
```

**Supported Models:**

| Provider   | Discovery Models               | Inference Models                         |
| ---------- | ------------------------------ | ---------------------------------------- |
| **OpenAI** | gpt-4-turbo, gpt-4, gpt-4o     | gpt-3.5-turbo-1106, gpt-3.5-turbo, gpt-4 |
| **Gemini** | gemini-1.5-pro, gemini-1.0-pro | gemini-1.5-flash, gemini-1.0-pro         |

**Default Models by Provider:**

- **OpenAI**: Discovery = gpt-4-turbo, Inference = gpt-3.5-turbo-1106
- **Gemini**: Discovery = gemini-1.5-pro, Inference = gemini-1.5-flash

#### Methods

**`discover_structure(task_description, context, input_output_pairs, constraints)`**

- Discovers the PGM structure using the discovery model
- Returns: Natural language description of the PGM structure

**`predict(question, options, context_data, num_samples=3)`**

- Performs probabilistic prediction using vPGM
- Returns: `(final_prob_dist, categorical_predictions)`
  - `final_prob_dist`: Dictionary mapping options to probabilities
  - `categorical_predictions`: List of categorical choices from each sample

**`train_bayes_vpgm(dev_data, beta=1.0)`**

- Trains the BayesVPGM calibration parameter
- `dev_data`: List of tuples `(initial_probs, sample_counts, true_label_index)`
- `beta`: Weight for calibration loss (default: 1.0)
- Returns: Optimal lambda value

**`predict_bayes_vpgm(question, options, context_data, num_samples=3)`**

- Makes calibrated predictions using trained lambda
- Returns: Dictionary mapping options to calibrated probabilities

## Architecture

The implementation follows a faithful representation of the paper's methodology:

```
┌─────────────────────────────────────────────────────────────┐
│                    VPGM_System                              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. Graphical Structure Discovery                          │
│     └─> discover_structure()                               │
│         - Uses powerful LLM (GPT-4)                         │
│         - Defines latent variables Z = {Z1, Z2, ..., Zn}    │
│         - Establishes variable dependencies                 │
│                                                             │
│  2. Prompting-Based Inference                               │
│     └─> predict()                                           │
│         - Constructs inference prompts                      │
│         - Uses cheaper LLM (GPT-3.5)                        │
│         - Samples multiple responses                        │
│         - Averages probability distributions                │
│                                                             │
│  3. BayesVPGM Extension (Optional)                          │
│     ├─> train_bayes_vpgm()                                  │
│     │   - Optimizes calibration parameter λ                 │
│     │   - Minimizes cross-entropy + calibration loss        │
│     └─> predict_bayes_vpgm()                                │
│         - Applies Bayesian posterior update                 │
│         - Returns calibrated probabilities                  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Configuration

### LLM Models

The default configuration uses:

- **Discovery Model**: `gpt-4-turbo` (for structure discovery)
- **Inference Model**: `gpt-3.5-turbo-1106` (for predictions)

You can customize these when initializing the system:

```python
vpgm = VPGM_System(
    discovery_model="gpt-4",
    inference_model="gpt-4",  # Use GPT-4 for both
    temperature=0.1
)
```

### Temperature

The `temperature` parameter controls randomness in LLM responses:

- Lower values (0.1-0.3): More deterministic, focused responses
- Higher values (0.7-1.0): More diverse, creative responses
- Paper recommendation: **0.2** for balanced performance

### Number of Samples

The `num_samples` parameter in `predict()` controls how many inference runs to perform:

- More samples: Better uncertainty estimation, higher cost
- Fewer samples: Faster, lower cost
- Paper recommendation: **3** samples for good balance

## Development Data for BayesVPGM

To train BayesVPGM, you need development data in the following format:

```python
dev_data = [
    (initial_probs, sample_counts, true_label_index),
    # ...
]
```

Where:

- `initial_probs`: List of initial probabilities from vPGM predict() (e.g., `[0.2, 0.5, 0.3]`)
- `sample_counts`: Counts of categorical predictions per option (e.g., `[1, 2, 0]` means option 0 chosen 1 time, option 1 chosen 2 times)
- `true_label_index`: Index of the correct answer (0-indexed)

### Generating Development Data

```python
# Example: Processing a development set
dev_data = []

for item in your_dev_set:
    # Run standard vPGM prediction
    initial_probs_dict, cat_preds = vpgm.predict(
        question=item['question'],
        options=item['options'],
        context_data=item['context'],
        num_samples=3
    )

    # Extract required information
    initial_probs = list(initial_probs_dict.values())
    sample_counts = np.bincount(cat_preds, minlength=len(item['options']))
    true_label_idx = item['options'].index(item['correct_answer'])

    dev_data.append((initial_probs, sample_counts, true_label_idx))

# Train BayesVPGM
vpgm.train_bayes_vpgm(dev_data, beta=1.0)
```

## Cost Considerations

vPGM uses LLM API calls, which have associated costs:

- **Structure Discovery**: 1 call per task type (using expensive model like GPT-4)
- **Standard Prediction**: `num_samples` calls per prediction (using cheaper model)
- **BayesVPGM Training**: Requires predictions on entire dev set

### Cost Optimization Tips

1. **Reuse structure discovery** across similar tasks
2. **Reduce num_samples** for faster/cheaper predictions (minimum 3 recommended)
3. **Use cheaper models** for inference (e.g., `gpt-3.5-turbo`)
4. **Cache structure** to avoid re-discovery

## Troubleshooting

### API Key Not Found

```
Error: OpenAI API key not found
```

**Solution**: Set the `OPENAI_API_KEY` environment variable

### Import Errors

```
ModuleNotFoundError: No module named 'openai'
```

**Solution**: Install dependencies with `pip install -r requirements.txt`

### Parsing Errors

If probability parsing fails, the system will:

1. Try multiple regex patterns
2. Fall back to uniform distribution
3. Log a warning

You can improve parsing by adjusting the prompt format in `_construct_inference_prompt()`.

### Lambda Training Issues

```
ValueError: BayesVPGM not trained
```

**Solution**: Call `train_bayes_vpgm()` before using `predict_bayes_vpgm()`

## Paper Reference

This implementation is based on:

**Verbalized Probabilistic Graphical Modeling**  
arXiv:2406.05516v3  
[https://arxiv.org/abs/2406.05516](https://arxiv.org/abs/2406.05516)

## License

This implementation is provided for research and educational purposes. Please refer to the original paper for citation requirements.

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{vpgm2024,
  title={Verbalized Probabilistic Graphical Modeling},
  author={[Authors from paper]},
  journal={arXiv preprint arXiv:2406.05516},
  year={2024}
}
```

## Contributing

Contributions are welcome! Please ensure:

- Code follows the existing style
- Examples are tested with actual LLM calls
- Documentation is updated accordingly

## Contact

For questions or issues, please refer to the original paper or open an issue in this repository.
