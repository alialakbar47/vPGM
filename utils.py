#
# utils.py
#
# Utility functions and prompt templates for vPGM
#

import re
from typing import Dict, List, Tuple


# ============================================================================
# Prompt Templates
# ============================================================================

STRUCTURE_DISCOVERY_TEMPLATE = """
Develop a Bayesian inference framework, denoted as P(Y|Z), to achieve the task: {task_description}. 
This entails identifying and defining a set of latent variables, Z = {{Z1, Z2,..., Zn}}, with n ≤ {max_variables}. 
These variables should capture the decision-making process of an expert evaluating an answer option.

Task Description: {task_description}

Context: {context}

Input-Output Data Pairs: {input_output_pairs}

Prior Knowledge and Constraints: {constraints}

First, define the latent variables. Each variable should represent a distinct aspect of the reasoning process.
Then, define the dependencies between the variables (e.g., X -> Z1, Z1 -> Z3) where X is the observed input.
Finally, describe how these variables combine to produce the final prediction Y.

Provide your response in a clear, structured format that can guide probabilistic inference.
"""


INFERENCE_TEMPLATE = """
You are a probabilistic reasoning agent. Your task is to evaluate the probability of each answer option 
being correct using Bayesian inference.

Question: {question}

Options:
{options_formatted}

Context Data: {context_data}

You must perform step-by-step probabilistic reasoning based on the following discovered framework:
--- FRAMEWORK START ---
{verbalized_structure}
--- FRAMEWORK END ---

Instructions:
1. For each latent variable in the framework, provide:
   - A verbal explanation of your reasoning
   - A numerical probability or confidence score (0.0 to 1.0)

2. Show how these variables combine to form the final prediction.

3. Conclude with the probability distribution over the answer options in this exact format:
   P(Y={option_1}) = 0.XXX
   P(Y={option_2}) = 0.XXX
   ...

Be precise with the option names in your final probabilities.
"""


# ============================================================================
# Parsing Utilities
# ============================================================================

def extract_probabilities(text: str, options: List[str]) -> Dict[str, float]:
    """
    Extract probabilities from LLM output text.
    
    Args:
        text: The LLM output text containing probability statements
        options: List of option strings to search for
        
    Returns:
        Dictionary mapping options to probabilities (normalized)
    """
    prob_dict = {option: 0.0 for option in options}
    
    for option in options:
        # Escape special regex characters in option
        escaped_option = re.escape(option)
        
        # Try multiple patterns
        patterns = [
            rf"P\(Y\s*=\s*{escaped_option}\)\s*=\s*([0-9]*\.?[0-9]+)",
            rf"P\({escaped_option}\)\s*=\s*([0-9]*\.?[0-9]+)",
            rf"{escaped_option}\s*:\s*([0-9]*\.?[0-9]+)",
            rf"{escaped_option}.*?([0-9]*\.?[0-9]+)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    prob_dict[option] = float(match.group(1))
                    break
                except (ValueError, IndexError):
                    continue
    
    # Normalize probabilities
    total = sum(prob_dict.values())
    if total > 0:
        prob_dict = {k: v / total for k, v in prob_dict.items()}
    else:
        # Uniform distribution as fallback
        uniform = 1.0 / len(options)
        prob_dict = {k: uniform for k in options}
    
    return prob_dict


def format_options(options: List[str]) -> str:
    """
    Format options list for display in prompts.
    
    Args:
        options: List of option strings
        
    Returns:
        Formatted string with numbered options
    """
    return "\n".join([f"{i+1}. {opt}" for i, opt in enumerate(options)])


def validate_probabilities(prob_dict: Dict[str, float], tolerance: float = 0.01) -> bool:
    """
    Validate that probabilities sum to approximately 1.0.
    
    Args:
        prob_dict: Dictionary of probabilities
        tolerance: Acceptable deviation from 1.0
        
    Returns:
        True if valid, False otherwise
    """
    total = sum(prob_dict.values())
    return abs(total - 1.0) < tolerance


# ============================================================================
# Data Processing Utilities
# ============================================================================

def prepare_dev_data(predictions: List[Dict], true_labels: List[int]) -> List[Tuple]:
    """
    Prepare development data for BayesVPGM training.
    
    Args:
        predictions: List of prediction dictionaries, each containing:
            - 'initial_probs': dict mapping options to probabilities
            - 'categorical_preds': list of categorical predictions
        true_labels: List of true label indices
        
    Returns:
        List of tuples (initial_probs, sample_counts, true_label_index)
    """
    import numpy as np
    
    dev_data = []
    
    for pred, true_label in zip(predictions, true_labels):
        initial_probs = list(pred['initial_probs'].values())
        categorical_preds = pred['categorical_preds']
        
        # Count how many times each option was chosen
        num_options = len(initial_probs)
        sample_counts = np.bincount(categorical_preds, minlength=num_options)
        
        dev_data.append((initial_probs, sample_counts.tolist(), true_label))
    
    return dev_data


def calculate_accuracy(predictions: List[int], true_labels: List[int]) -> float:
    """
    Calculate prediction accuracy.
    
    Args:
        predictions: List of predicted label indices
        true_labels: List of true label indices
        
    Returns:
        Accuracy as a float between 0 and 1
    """
    if len(predictions) != len(true_labels):
        raise ValueError("Predictions and labels must have same length")
    
    correct = sum(p == t for p, t in zip(predictions, true_labels))
    return correct / len(predictions)


def calculate_calibration_error(prob_dists: List[Dict[str, float]], 
                                true_labels: List[int],
                                num_bins: int = 10) -> float:
    """
    Calculate Expected Calibration Error (ECE).
    
    Args:
        prob_dists: List of probability distributions (dicts)
        true_labels: List of true label indices
        num_bins: Number of bins for calibration
        
    Returns:
        Expected Calibration Error
    """
    import numpy as np
    
    confidences = []
    accuracies_per_confidence = []
    
    for prob_dist, true_label in zip(prob_dists, true_labels):
        probs = list(prob_dist.values())
        predicted_label = np.argmax(probs)
        confidence = max(probs)
        is_correct = (predicted_label == true_label)
        
        confidences.append(confidence)
        accuracies_per_confidence.append(is_correct)
    
    confidences = np.array(confidences)
    accuracies = np.array(accuracies_per_confidence)
    
    # Create bins
    bins = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    
    for i in range(num_bins):
        bin_mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if bin_mask.sum() > 0:
            bin_accuracy = accuracies[bin_mask].mean()
            bin_confidence = confidences[bin_mask].mean()
            bin_size = bin_mask.sum()
            ece += (bin_size / len(confidences)) * abs(bin_accuracy - bin_confidence)
    
    return ece


# ============================================================================
# Display Utilities
# ============================================================================

def print_probability_distribution(prob_dist: Dict[str, float], title: str = "Probability Distribution"):
    """
    Pretty print a probability distribution.
    
    Args:
        prob_dist: Dictionary mapping options to probabilities
        title: Title for the output
    """
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    
    # Sort by probability (descending)
    sorted_items = sorted(prob_dist.items(), key=lambda x: x[1], reverse=True)
    
    for option, prob in sorted_items:
        bar_length = int(prob * 40)  # Scale bar to 40 chars max
        bar = "█" * bar_length
        print(f"{option:<30} {prob:6.4f} {bar}")
    
    print("=" * 70)


def print_comparison(standard_probs: Dict[str, float], 
                    bayes_probs: Dict[str, float],
                    true_answer: str = None):
    """
    Print a comparison between standard vPGM and BayesVPGM predictions.
    
    Args:
        standard_probs: Probability distribution from standard vPGM
        bayes_probs: Probability distribution from BayesVPGM
        true_answer: Optional true answer to highlight
    """
    print("\n" + "=" * 90)
    print("Comparison: Standard vPGM vs BayesVPGM")
    print("=" * 90)
    
    print(f"{'Option':<35} {'vPGM':<15} {'BayesVPGM':<15} {'Difference':<15}")
    print("-" * 90)
    
    for option in standard_probs.keys():
        std_prob = standard_probs[option]
        bayes_prob = bayes_probs[option]
        diff = bayes_prob - std_prob
        
        marker = " ← TRUE" if option == true_answer else ""
        
        print(f"{option:<35} {std_prob:<15.4f} {bayes_prob:<15.4f} "
              f"{diff:+.4f}{marker}")
    
    print("=" * 90)
    
    std_best = max(standard_probs, key=standard_probs.get)
    bayes_best = max(bayes_probs, key=bayes_probs.get)
    
    print(f"\nStandard vPGM → {std_best} ({standard_probs[std_best]:.2%})")
    print(f"BayesVPGM     → {bayes_best} ({bayes_probs[bayes_best]:.2%})")
    
    if true_answer:
        std_correct = "✓" if std_best == true_answer else "✗"
        bayes_correct = "✓" if bayes_best == true_answer else "✗"
        print(f"\nCorrect: vPGM {std_correct} | BayesVPGM {bayes_correct}")
