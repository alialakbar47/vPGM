# vPGM Quick Reference Guide

## Installation & Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set API key (choose one method)
# Method 1: Environment variable (PowerShell)
$env:OPENAI_API_KEY="sk-..."

# Method 2: Create .env file
cp .env.example .env
# Edit .env and add your key

# Test installation
python test_vpgm.py
```

## Basic Usage

### 1. Initialize System

```python
from vpgm_system import VPGM_System

vpgm = VPGM_System(
    discovery_model="gpt-4-turbo",
    inference_model="gpt-3.5-turbo-1106",
    temperature=0.2
)
```

### 2. Discover Structure (once per task type)

```python
vpgm.discover_structure(
    task_description="Your task description",
    context="Domain context",
    input_output_pairs="Example pairs",
    constraints="Max 4 latent variables"
)
```

### 3. Make Predictions

```python
probs, predictions = vpgm.predict(
    question="Your question?",
    options=["Option A", "Option B", "Option C"],
    context_data="Additional context",
    num_samples=3
)
```

## BayesVPGM Usage

### 1. Prepare Development Data

```python
# Run vPGM on dev set
dev_data = []
for item in dev_set:
    probs, preds = vpgm.predict(item['q'], item['opts'], item['ctx'])
    initial_probs = list(probs.values())
    sample_counts = np.bincount(preds, minlength=len(item['opts']))
    dev_data.append((initial_probs, sample_counts, item['answer_idx']))
```

### 2. Train BayesVPGM

```python
optimal_lambda = vpgm.train_bayes_vpgm(dev_data, beta=1.0)
```

### 3. Make Calibrated Predictions

```python
calibrated_probs = vpgm.predict_bayes_vpgm(
    question="Your question?",
    options=["A", "B", "C"],
    context_data="Context",
    num_samples=3
)
```

## Common Patterns

### Pattern 1: Batch Processing

```python
results = []
for item in test_set:
    probs, _ = vpgm.predict(item['q'], item['opts'], item['ctx'])
    results.append(probs)
```

### Pattern 2: Using Utilities

```python
from utils import print_probability_distribution, print_comparison

# Display results nicely
print_probability_distribution(probs, "Results")

# Compare methods
print_comparison(standard_probs, bayes_probs, true_answer)
```

### Pattern 3: Configuration Management

```python
from config import VPGMConfig

VPGMConfig.validate()  # Check API key
VPGMConfig.print_config()  # Show settings

vpgm = VPGM_System(
    discovery_model=VPGMConfig.DISCOVERY_MODEL,
    inference_model=VPGMConfig.INFERENCE_MODEL,
    temperature=VPGMConfig.TEMPERATURE
)
```

## Key Parameters

| Parameter         | Default              | Description                   |
| ----------------- | -------------------- | ----------------------------- |
| `discovery_model` | `gpt-4-turbo`        | Model for structure discovery |
| `inference_model` | `gpt-3.5-turbo-1106` | Model for inference           |
| `temperature`     | `0.2`                | LLM temperature (0.0-1.0)     |
| `num_samples`     | `3`                  | Number of inference samples   |
| `beta`            | `1.0`                | BayesVPGM calibration weight  |

## Output Format

### predict() returns:

```python
(
    {  # Probability distribution
        "Option A": 0.45,
        "Option B": 0.35,
        "Option C": 0.20
    },
    [0, 1, 0]  # Categorical predictions per sample
)
```

### predict_bayes_vpgm() returns:

```python
{  # Calibrated probabilities
    "Option A": 0.48,
    "Option B": 0.32,
    "Option C": 0.20
}
```

## Error Handling

```python
try:
    vpgm.discover_structure(...)
except ValueError as e:
    print(f"Structure discovery failed: {e}")
except Exception as e:
    print(f"API error: {e}")

try:
    probs = vpgm.predict_bayes_vpgm(...)
except ValueError:
    print("Train BayesVPGM first!")
```

## Performance Tips

1. **Reuse structure**: Call `discover_structure()` once, use for many predictions
2. **Reduce samples**: Use `num_samples=1` for faster (less accurate) predictions
3. **Batch requests**: Process multiple items in sequence to reuse structure
4. **Cache results**: Save discovered structures to avoid re-discovery
5. **Use cheaper models**: Try `gpt-3.5-turbo` for both if cost is a concern

## Debugging

### Enable detailed output:

```python
# The system prints progress automatically
# For more details, check LLM responses:
vpgm.verbalized_structure  # See discovered structure
```

### Check parsing:

```python
from utils import extract_probabilities

# Manually test probability extraction
text = "P(Y=Option A) = 0.5\nP(Y=Option B) = 0.5"
probs = extract_probabilities(text, ["Option A", "Option B"])
print(probs)
```

## Examples

See `main.py` for three complete examples:

- `example_basic_vpgm()` - Standard usage
- `example_bayes_vpgm()` - With calibration
- `example_comparison()` - Side-by-side comparison

## File Structure

```
PGM_Project_vPGM/
├── vpgm_system.py      # Main implementation
├── config.py           # Configuration management
├── utils.py            # Helper functions
├── main.py             # Usage examples
├── test_vpgm.py        # Installation test
├── requirements.txt    # Dependencies
├── README.md           # Full documentation
└── .env.example        # Environment template
```

## Troubleshooting

| Issue                 | Solution                                                          |
| --------------------- | ----------------------------------------------------------------- |
| Import errors         | Run `pip install -r requirements.txt`                             |
| API key not found     | Set `OPENAI_API_KEY` environment variable                         |
| Parsing failures      | Check LLM output format, adjust regex in `_parse_probabilities()` |
| BayesVPGM not trained | Call `train_bayes_vpgm()` before `predict_bayes_vpgm()`           |
| High API costs        | Reduce `num_samples`, use cheaper models                          |

## Next Steps

1. Run `python test_vpgm.py` to verify installation
2. Uncomment an example in `main.py` and run it
3. Adapt examples to your specific use case
4. Train BayesVPGM on your development set for best results

## Resources

- Paper: https://arxiv.org/abs/2406.05516
- Full docs: See README.md
- Examples: See main.py
