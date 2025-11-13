# vPGM Implementation - Start Here!

Welcome to the **Verbalized Probabilistic Graphical Modeling (vPGM)** implementation!

## 🚀 Quick Start (3 Steps)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Your API Key

Choose one provider (or set both):

**OpenAI:**

```powershell
$env:OPENAI_API_KEY="your-openai-api-key-here"
```

**Google Gemini:**

```powershell
$env:GEMINI_API_KEY="your-gemini-api-key-here"
```

### 3. Run an Example

```bash
python simple_example.py
```

## 📚 What is vPGM?

vPGM uses Large Language Models to simulate Probabilistic Graphical Models through natural language reasoning. Instead of building explicit numerical graphs, it orchestrates LLM calls to perform probabilistic inference.

**Supports:** OpenAI GPT models and Google Gemini models  
**Based on:** "Verbalized Probabilistic Graphical Modeling" (arXiv:2406.05516v3)

## 📂 Important Files

### Start Here

- **README.md** - Complete documentation
- **QUICKSTART.md** - Quick reference guide
- **simple_example.py** - Minimal working example

### Core Code

- **vpgm_system.py** - Main implementation
- **utils.py** - Helper functions
- **config.py** - Configuration

### Examples

- **simple_example.py** - Basic usage (easiest)
- **example_gemini.py** - Gemini-specific example
- **compare_providers.py** - Compare OpenAI vs Gemini
- **main.py** - Three comprehensive examples

### Setup

- **setup_guide.py** - Interactive setup wizard
- **test_vpgm.py** - Verify installation
- **requirements.txt** - Dependencies

## 🎯 Usage Overview

### Basic vPGM

```python
from vpgm_system import VPGM_System

# 1. Create system
vpgm = VPGM_System()

# 2. Discover structure (once per task)
vpgm.discover_structure(
    task_description="Answer questions",
    context="Question context",
    input_output_pairs="Examples",
    constraints="Max 4 variables"
)

# 3. Make predictions
probs, _ = vpgm.predict(
    question="Your question?",
    options=["A", "B", "C"],
    context_data="Context",
    num_samples=3
)

print(probs)  # {'A': 0.5, 'B': 0.3, 'C': 0.2}
```

### BayesVPGM (Calibrated)

```python
# Train on dev set
dev_data = prepare_dev_data(...)
vpgm.train_bayes_vpgm(dev_data)

# Get calibrated predictions
calibrated_probs = vpgm.predict_bayes_vpgm(
    question="Your question?",
    options=["A", "B", "C"],
    context_data="Context"
)
```

## 🛠️ Setup Help

### Option 1: Interactive Setup

```bash
python setup_guide.py
```

### Option 2: Manual Setup

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set API key
$env:OPENAI_API_KEY="your-key"

# 3. Test
python test_vpgm.py

# 4. Run
python simple_example.py
```

## 📖 Documentation Guide

| Document                 | Purpose               | Read When               |
| ------------------------ | --------------------- | ----------------------- |
| **INDEX.md** (this file) | Starting point        | First time              |
| **README.md**            | Full docs             | Setting up              |
| **QUICKSTART.md**        | Quick reference       | Need quick help         |
| **FILE_OVERVIEW.md**     | All files explained   | Understanding structure |
| **PROJECT_SUMMARY.md**   | Architecture & design | Developing/customizing  |

## 💡 Examples Guide

| File                    | Level        | Description                         |
| ----------------------- | ------------ | ----------------------------------- |
| **simple_example.py**   | Beginner     | Minimal code, easiest to understand |
| **main.py** - Example 1 | Intermediate | Basic vPGM workflow                 |
| **main.py** - Example 2 | Advanced     | BayesVPGM with training             |
| **main.py** - Example 3 | Advanced     | Compare both methods                |

## ⚙️ Key Components

### VPGM_System Class

The main class with these key methods:

- `discover_structure()` - Define PGM with LLM
- `predict()` - Make probabilistic predictions
- `train_bayes_vpgm()` - Train calibration
- `predict_bayes_vpgm()` - Calibrated predictions

### Three-Stage Pipeline

1. **Structure Discovery** - GPT-4 defines latent variables
2. **Inference Sampling** - GPT-3.5 performs reasoning (3x)
3. **Prediction Aggregation** - Average results

### BayesVPGM Extension

- Learns calibration parameter λ (lambda)
- Optimizes on development set
- Improves prediction accuracy
- Better probability calibration

## 🎓 Learning Path

### Beginner Path

1. Read this INDEX.md
2. Run `setup_guide.py`
3. Read **QUICKSTART.md** (sections 1-2)
4. Run `simple_example.py`
5. Modify `simple_example.py` for your task

### Intermediate Path

1. Read **README.md** (Overview + Quick Start)
2. Run **main.py** Example 1
3. Read **QUICKSTART.md** (all sections)
4. Adapt Example 1 for your use case
5. Explore utility functions in **utils.py**

### Advanced Path

1. Read **PROJECT_SUMMARY.md**
2. Study **vpgm_system.py** implementation
3. Run all examples in **main.py**
4. Implement BayesVPGM training
5. Customize prompts and methods

## 🔧 Common Tasks

### Test Installation

```bash
python test_vpgm.py
```

### Run Minimal Example

```bash
python simple_example.py
```

### Run Full Examples

```bash
# Edit main.py and uncomment an example
python main.py
```

### Check Configuration

```python
from config import VPGMConfig
VPGMConfig.print_config()
```

## ❓ Troubleshooting

### Import Errors?

```bash
pip install -r requirements.txt
```

### API Key Error?

```powershell
$env:OPENAI_API_KEY="your-key"
# Or create .env file
```

### Need Help?

- See **README.md** - Troubleshooting section
- See **QUICKSTART.md** - Debugging section
- Run `python test_vpgm.py`

## 📊 Project Structure

```
PGM_Project_vPGM/
│
├── 📘 Documentation
│   ├── INDEX.md              ← You are here!
│   ├── README.md             ← Full documentation
│   ├── QUICKSTART.md         ← Quick reference
│   ├── FILE_OVERVIEW.md      ← All files explained
│   └── PROJECT_SUMMARY.md    ← Architecture details
│
├── 🐍 Core Implementation
│   ├── vpgm_system.py        ← Main vPGM class
│   ├── utils.py              ← Helper functions
│   └── config.py             ← Configuration
│
├── 📝 Examples
│   ├── simple_example.py     ← Start here!
│   └── main.py               ← Full examples
│
├── 🔧 Setup & Testing
│   ├── setup_guide.py        ← Interactive setup
│   ├── test_vpgm.py          ← Installation test
│   ├── requirements.txt      ← Dependencies
│   └── .env.example          ← Config template
│
└── 📄 Other
    ├── .gitignore
    └── vPGM.pdf              ← Original paper
```

## 🎯 Next Steps

Choose your path:

### I want to quickly test it

→ Run `python simple_example.py`

### I want to learn how it works

→ Read **README.md**, then run examples in **main.py**

### I want to use it in my project

→ Read **QUICKSTART.md**, adapt `simple_example.py`

### I want to understand the implementation

→ Read **PROJECT_SUMMARY.md**, study **vpgm_system.py**

### I want to implement BayesVPGM

→ Read **README.md** (BayesVPGM section), run **main.py** Example 2

## 📞 Support

- **Setup issues**: Run `setup_guide.py`
- **Quick help**: See **QUICKSTART.md**
- **Detailed help**: See **README.md**
- **Code questions**: See **PROJECT_SUMMARY.md**
- **File questions**: See **FILE_OVERVIEW.md**

## 📄 Paper Reference

This implementation is based on:
**"Verbalized Probabilistic Graphical Modeling"**  
arXiv:2406.05516v3  
https://arxiv.org/abs/2406.05516

## ✅ Pre-flight Checklist

Before running examples, make sure:

- [ ] Python 3.8+ installed
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] OPENAI_API_KEY set
- [ ] Ran `python test_vpgm.py` successfully

## 🚀 Ready to Go?

```bash
# Quick test (1 minute)
python simple_example.py

# Full example (5 minutes)
python main.py

# Interactive setup (if needed)
python setup_guide.py
```

---

**Version:** 1.0  
**Status:** Production Ready  
**Last Updated:** November 2025

---

Need help? Start with **README.md** or run **setup_guide.py**!
