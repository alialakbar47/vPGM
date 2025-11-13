# vPGM Project - File Overview

## Complete File Listing

### Core Implementation (3 files)

```
vpgm_system.py          Main vPGM implementation with all methods
config.py               Configuration management and environment loading
utils.py                Utility functions, templates, and helpers
```

### Examples & Usage (3 files)

```
simple_example.py       Minimal working example (easiest to start)
main.py                 Three comprehensive examples with explanations
test_vpgm.py           Installation verification and testing
```

### Setup & Configuration (3 files)

```
setup_guide.py          Interactive setup wizard
requirements.txt        Python package dependencies
.env.example            Environment variable template
```

### Documentation (4 files)

```
README.md               Complete documentation (436 lines)
QUICKSTART.md           Quick reference guide (220 lines)
PROJECT_SUMMARY.md      Implementation summary and architecture
FILE_OVERVIEW.md        This file
```

### Project Files (2 files)

```
.gitignore              Git exclusion rules
vPGM.pdf               Original research paper (if available)
```

---

## Recommended Reading Order

### For New Users:

1. **README.md** - Start here for overview and installation
2. **QUICKSTART.md** - Quick reference for common tasks
3. **simple_example.py** - See minimal working code
4. **main.py** - Explore detailed examples

### For Developers:

1. **PROJECT_SUMMARY.md** - Architecture and design decisions
2. **vpgm_system.py** - Core implementation
3. **utils.py** - Helper functions
4. **config.py** - Configuration system

### For Implementation:

1. Run **setup_guide.py** - Interactive setup
2. Run **test_vpgm.py** - Verify installation
3. Edit **simple_example.py** - Quick test
4. Customize **main.py** - Full workflow

---

## File Purposes & Descriptions

### vpgm_system.py (513 lines)

**Purpose:** Core implementation of vPGM framework

**Contains:**

- `VPGM_System` class with all methods
- Structure discovery logic
- Inference prompt construction
- Probability parsing
- Multi-sample prediction
- BayesVPGM training and prediction
- API retry logic

**Key Methods:**

- `discover_structure()` - LLM-based PGM discovery
- `predict()` - Standard vPGM prediction
- `train_bayes_vpgm()` - Lambda optimization
- `predict_bayes_vpgm()` - Calibrated prediction

---

### config.py (66 lines)

**Purpose:** Configuration management

**Contains:**

- `VPGMConfig` class
- Environment variable loading
- Default values
- Validation functions
- Configuration display

**Features:**

- Loads from .env file
- Environment variable overrides
- Sensible defaults
- API key validation

---

### utils.py (321 lines)

**Purpose:** Helper functions and utilities

**Contains:**

- Prompt templates
- Probability extraction
- Data preparation functions
- Accuracy calculation
- Calibration error (ECE)
- Display utilities
- Comparison functions

**Modules:**

- Prompt Templates
- Parsing Utilities
- Data Processing
- Display Utilities

---

### simple_example.py (67 lines)

**Purpose:** Minimal working example

**Shows:**

- Basic system initialization
- Structure discovery
- Single prediction
- Result display

**Best for:**

- Quick start
- Testing setup
- Learning basics
- Template for simple use cases

---

### main.py (257 lines)

**Purpose:** Comprehensive examples

**Contains:**

- Example 1: Basic vPGM
- Example 2: BayesVPGM with training
- Example 3: Method comparison

**Shows:**

- Complete workflows
- Development data preparation
- Training process
- Result comparison
- Best practices

---

### test_vpgm.py (132 lines)

**Purpose:** Installation and setup testing

**Tests:**

- Python package imports
- VPGM_System instantiation
- API key configuration
- Config module loading

**Usage:**

```bash
python test_vpgm.py
```

---

### setup_guide.py (166 lines)

**Purpose:** Interactive setup wizard

**Features:**

- Python version check
- Dependency verification
- API key setup
- .env file creation
- Step-by-step guidance

**Usage:**

```bash
python setup_guide.py
```

---

### requirements.txt (11 lines)

**Purpose:** Python dependencies

**Packages:**

- openai>=1.0.0
- numpy>=1.24.0
- scipy>=1.10.0
- python-dotenv>=1.0.0 (optional)

**Install:**

```bash
pip install -r requirements.txt
```

---

### .env.example (12 lines)

**Purpose:** Environment configuration template

**Contains:**

- API key placeholder
- Optional model overrides
- Optional parameter settings

**Usage:**

```bash
cp .env.example .env
# Edit .env with your values
```

---

### README.md (436 lines)

**Purpose:** Complete project documentation

**Sections:**

- Overview and features
- Installation instructions
- Quick start guide
- API reference
- Architecture explanation
- Usage examples
- Configuration options
- Development data preparation
- Cost considerations
- Troubleshooting
- Paper reference

---

### QUICKSTART.md (220 lines)

**Purpose:** Quick reference guide

**Sections:**

- Installation & setup (minimal steps)
- Basic usage patterns
- BayesVPGM workflow
- Common patterns
- Parameter reference
- Error handling
- Performance tips
- Debugging guide

---

### PROJECT_SUMMARY.md (381 lines)

**Purpose:** Implementation overview

**Sections:**

- Project overview
- Component descriptions
- Architecture diagrams
- Key features
- Technical decisions
- Testing strategy
- Performance analysis
- Future enhancements
- Paper compliance
- File statistics

---

### .gitignore (40 lines)

**Purpose:** Git exclusion rules

**Excludes:**

- Python cache files
- Virtual environments
- .env files (sensitive)
- IDE configurations
- OS-specific files
- Logs and outputs

---

## Quick Command Reference

### Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Interactive setup
python setup_guide.py

# Test installation
python test_vpgm.py
```

### Run Examples

```bash
# Simplest example
python simple_example.py

# Full examples (edit main.py first to uncomment)
python main.py
```

### Set API Key

```powershell
# PowerShell (temporary)
$env:OPENAI_API_KEY="your-key"

# Or create .env file (persistent)
echo "OPENAI_API_KEY=your-key" > .env
```

---

## File Size Summary

| Category            | Files  | Total Lines |
| ------------------- | ------ | ----------- |
| Core Implementation | 3      | ~900        |
| Examples            | 3      | ~456        |
| Documentation       | 4      | ~1200       |
| Setup & Config      | 3      | ~189        |
| **Total**           | **13** | **~2745**   |

---

## File Dependencies

```
vpgm_system.py
  ├── openai (external)
  ├── numpy (external)
  └── scipy (external)

config.py
  └── python-dotenv (external, optional)

utils.py
  ├── numpy (external)
  └── vpgm_system.py (for type hints)

main.py
  ├── vpgm_system.py
  └── numpy (external)

simple_example.py
  └── vpgm_system.py

test_vpgm.py
  ├── vpgm_system.py
  └── config.py (optional)

setup_guide.py
  └── (no dependencies)
```

---

## Getting Started Checklist

- [ ] Read README.md
- [ ] Run setup_guide.py
- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Set OPENAI_API_KEY
- [ ] Run test_vpgm.py
- [ ] Try simple_example.py
- [ ] Read QUICKSTART.md
- [ ] Explore main.py examples
- [ ] Review PROJECT_SUMMARY.md for architecture
- [ ] Customize for your use case

---

## Support & Next Steps

### Documentation

- Start: **README.md**
- Quick ref: **QUICKSTART.md**
- Architecture: **PROJECT_SUMMARY.md**

### Examples

- Minimal: **simple_example.py**
- Complete: **main.py**

### Help

- Setup: **setup_guide.py**
- Testing: **test_vpgm.py**
- Paper: **vPGM.pdf** (arXiv:2406.05516v3)

---

## License & Citation

This implementation is based on the vPGM paper. If you use this code, please cite:

```bibtex
@article{vpgm2024,
  title={Verbalized Probabilistic Graphical Modeling},
  journal={arXiv preprint arXiv:2406.05516},
  year={2024}
}
```

---

**Last Updated:** November 2025  
**Version:** 1.0  
**Status:** Production Ready
