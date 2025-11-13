# Using vPGM with Google Gemini

This guide shows you how to use vPGM with Google's Gemini models instead of OpenAI.

## Why Use Gemini?

- **Free tier available** - Generous free quota for testing
- **Fast inference** - Gemini Flash is very fast
- **Latest technology** - Google's newest multimodal AI
- **Cost effective** - Competitive pricing
- **No credit card required** - Get started immediately with free tier

## Quick Setup

### 1. Get Your Gemini API Key

1. Go to [Google AI Studio](https://ai.google.dev/)
2. Click "Get API Key"
3. Create a new API key (free, no credit card needed)
4. Copy your API key

### 2. Set Environment Variable

**PowerShell:**

```powershell
$env:GEMINI_API_KEY="your-gemini-api-key-here"
```

**Linux/Mac:**

```bash
export GEMINI_API_KEY="your-gemini-api-key-here"
```

**Or use .env file:**

```bash
# Add to .env file
GEMINI_API_KEY=your-gemini-api-key-here
```

### 3. Install Required Package

```bash
pip install google-generativeai
```

Or install all requirements:

```bash
pip install -r requirements.txt
```

## Usage Examples

### Auto-Detection (Easiest)

The system automatically uses Gemini if the API key is set:

```python
from vpgm_system import VPGM_System

# Automatically uses Gemini if GEMINI_API_KEY is set
vpgm = VPGM_System()

# Use normally
vpgm.discover_structure(...)
probs, _ = vpgm.predict(...)
```

### Explicit Gemini Provider

```python
from vpgm_system import VPGM_System

# Explicitly specify Gemini
vpgm = VPGM_System(provider="gemini")

# Or with custom models
vpgm = VPGM_System(
    provider="gemini",
    discovery_model="gemini-1.5-pro",
    inference_model="gemini-1.5-flash",
    temperature=0.2
)
```

### Complete Example

```python
from vpgm_system import VPGM_System

# Create system
vpgm = VPGM_System(provider="gemini")

# Discover structure
vpgm.discover_structure(
    task_description="Answer general knowledge questions",
    context="Multiple choice questions",
    input_output_pairs="Examples...",
    constraints="Use at most 4 latent variables"
)

# Make prediction
question = "What is the capital of France?"
options = ["London", "Paris", "Berlin"]
context = "Geography question"

probs, _ = vpgm.predict(question, options, context, num_samples=3)

for option, prob in probs.items():
    print(f"{option}: {prob:.2%}")
```

## Available Gemini Models

### Recommended Models

| Model                | Use Case            | Speed     | Cost     |
| -------------------- | ------------------- | --------- | -------- |
| **gemini-1.5-pro**   | Structure discovery | Medium    | Low      |
| **gemini-1.5-flash** | Inference (fast)    | Very Fast | Very Low |

### Default Configuration

When you use `provider="gemini"`, the system automatically uses:

- **Discovery**: `gemini-1.5-pro` (most capable)
- **Inference**: `gemini-1.5-flash` (fastest, most cost-effective)

### Other Available Models

- `gemini-1.0-pro` - Older but stable version
- More models at: https://ai.google.dev/models/gemini

## Comparison: OpenAI vs Gemini

| Feature             | OpenAI                | Gemini                       |
| ------------------- | --------------------- | ---------------------------- |
| **Free Tier**       | Limited trial credits | Generous free quota          |
| **Discovery Model** | gpt-4-turbo           | gemini-1.5-pro               |
| **Inference Model** | gpt-3.5-turbo         | gemini-1.5-flash             |
| **Speed**           | Fast                  | Very Fast (Flash)            |
| **Cost**            | $$                    | $                            |
| **API Setup**       | Credit card required  | No credit card for free tier |

## Running Examples

### Simple Example

```bash
python simple_example.py
```

### Gemini-Specific Example

```bash
python example_gemini.py
```

### Compare Both Providers

```bash
# Requires both API keys
python compare_providers.py
```

## Troubleshooting

### Import Error

```
ImportError: No module named 'google.generativeai'
```

**Solution:**

```bash
pip install google-generativeai
```

### API Key Not Found

```
ValueError: GEMINI_API_KEY or GOOGLE_API_KEY environment variable not set
```

**Solution:**

```powershell
$env:GEMINI_API_KEY="your-key-here"
```

### Both Keys Set - Wrong Provider Used

If you have both keys set and want to force Gemini:

```python
vpgm = VPGM_System(provider="gemini")
```

## Rate Limits

**Free Tier (as of 2024):**

- 15 requests per minute
- 1 million tokens per minute
- 1,500 requests per day

**Paid Tier:**

- Higher limits based on your plan
- See: https://ai.google.dev/pricing

## Best Practices

1. **Use Flash for Inference**: `gemini-1.5-flash` is fast and cheap
2. **Use Pro for Discovery**: `gemini-1.5-pro` for complex reasoning
3. **Start with Free Tier**: Test without costs
4. **Cache Structures**: Reuse discovered structures to save API calls
5. **Monitor Usage**: Check your quota at Google AI Studio

## Environment Variable Options

You can use either name:

```bash
GEMINI_API_KEY=your-key       # Preferred
GOOGLE_API_KEY=your-key       # Also works
```

Both are checked automatically.

## Code Examples

### Method 1: Auto-Detection

```python
# Set environment variable, then:
vpgm = VPGM_System()  # Auto-detects Gemini
```

### Method 2: Explicit Provider

```python
vpgm = VPGM_System(provider="gemini")
```

### Method 3: Custom Models

```python
vpgm = VPGM_System(
    provider="gemini",
    discovery_model="gemini-1.5-pro",
    inference_model="gemini-1.0-pro",  # Use older model
    temperature=0.3
)
```

### Method 4: Environment Config

```bash
# In .env file:
VPGM_PROVIDER=gemini
VPGM_GEMINI_DISCOVERY_MODEL=gemini-1.5-pro
VPGM_GEMINI_INFERENCE_MODEL=gemini-1.5-flash
```

```python
from config import VPGMConfig
vpgm = VPGM_System(
    provider=VPGMConfig.PROVIDER,
    discovery_model=VPGMConfig.GEMINI_DISCOVERY_MODEL,
    inference_model=VPGMConfig.GEMINI_INFERENCE_MODEL
)
```

## Next Steps

1. **Get your API key**: https://ai.google.dev/
2. **Run example**: `python example_gemini.py`
3. **Compare providers**: `python compare_providers.py` (if you have both keys)
4. **Read full docs**: See README.md

## Resources

- **Get API Key**: https://ai.google.dev/
- **Gemini Docs**: https://ai.google.dev/docs
- **Pricing**: https://ai.google.dev/pricing
- **Models**: https://ai.google.dev/models/gemini
- **Python SDK**: https://github.com/google/generative-ai-python

## Support

- For Gemini API issues: https://ai.google.dev/support
- For vPGM issues: See README.md or open an issue

---

**Happy modeling with Gemini! 🚀**
