#
# main.py
#
# Example usage of the vPGM (Verbalized Probabilistic Graphical Modeling) system
#

from vpgm_system import VPGM_System
import numpy as np


def example_basic_vpgm():
    """
    Demonstrates basic vPGM usage without BayesVPGM calibration.
    Works with both OpenAI and Google Gemini.
    """
    print("=" * 80)
    print("EXAMPLE 1: Basic vPGM Usage")
    print("=" * 80)
    
    # Initialize the vPGM system (auto-detects provider based on available API keys)
    vpgm = VPGM_System(
        # Uncomment to use specific provider:
        # provider="openai",  # Use OpenAI GPT models
        # provider="gemini",  # Use Google Gemini models
        temperature=0.2
    )
    
    print(f"\nUsing provider: {vpgm.provider}")
    print(f"Discovery model: {vpgm.discovery_model}")
    print(f"Inference model: {vpgm.inference_model}")

    # --- Stage 1: Structure Discovery (run once per task type) ---
    print("\n### STAGE 1: Structure Discovery ###\n")
    
    vpgm.discover_structure(
        task_description="Systematically determine the most probable answer for a science question.",
        context="The task involves analyzing scientific concepts, experimental setups, or natural phenomena to select the correct answer from multiple choices.",
        input_output_pairs="""
Example 1:
Input: Question: What happens to water when it freezes?
Options: A) It expands, B) It contracts, C) It stays the same size
Output: A) It expands

Example 2:
Input: Question: Which gas do plants absorb during photosynthesis?
Options: A) Oxygen, B) Carbon Dioxide, C) Nitrogen
Output: B) Carbon Dioxide
        """,
        constraints="Use at most 4 latent variables. The variables should capture domain knowledge, reasoning steps, and confidence assessment."
    )
    
    # --- Stage 2: Make a Prediction on a new instance ---
    print("\n### STAGE 2: Prediction ###\n")
    
    question = "Which solution has a higher concentration of pink particles?"
    options = ["Solution A", "Solution B", "Neither; their concentrations are the same"]
    context_data = """
Image description: Two beakers are shown side by side. 
Solution A contains 8 pink particles in 100mL of water.
Solution B contains 12 pink particles in 100mL of water.
Both solutions are at the same temperature.
    """
    
    # Using standard vPGM
    final_probs, categorical_preds = vpgm.predict(
        question=question,
        options=options,
        context_data=context_data,
        num_samples=3
    )
    
    print("\n" + "=" * 80)
    print("RESULTS: Standard vPGM")
    print("=" * 80)
    print(f"\nQuestion: {question}\n")
    print("Final Probability Distribution:")
    for option, prob in final_probs.items():
        print(f"  {option}: {prob:.4f}")
    
    best_answer = max(final_probs, key=final_probs.get)
    print(f"\nPredicted Answer: {best_answer}")
    print(f"Confidence: {final_probs[best_answer]:.2%}")


def example_bayes_vpgm():
    """
    Demonstrates BayesVPGM usage with calibration on a development set.
    """
    print("\n\n" + "=" * 80)
    print("EXAMPLE 2: BayesVPGM with Calibration")
    print("=" * 80)
    
    # Initialize the vPGM system
    vpgm = VPGM_System(
        discovery_model="gpt-4-turbo",
        inference_model="gpt-3.5-turbo-1106",
        temperature=0.2
    )

    # Discover structure (same as before)
    print("\n### STAGE 1: Structure Discovery ###\n")
    vpgm.discover_structure(
        task_description="Systematically determine the most probable answer for a science question.",
        context="Scientific reasoning and problem solving.",
        input_output_pairs="See previous examples...",
        constraints="Use at most 4 latent variables."
    )
    
    # --- Prepare development data for BayesVPGM training ---
    print("\n### STAGE 2: Preparing Development Data ###\n")
    print("Note: In a real scenario, you would run vPGM on your actual dev set.")
    print("Here we simulate some development data for demonstration.\n")
    
    # Simulated development data
    # In practice, you would generate this by running vpgm.predict() on each dev example
    # Format: (initial_probs, sample_counts, true_label_index)
    dev_data = [
        # Example 1: initial_probs=[0.2, 0.5, 0.3], samples voted [1, 1, 0], true=1
        ([0.2, 0.5, 0.3], [1, 2, 0], 1),
        # Example 2: initial_probs=[0.6, 0.3, 0.1], samples voted [0, 0, 0], true=0
        ([0.6, 0.3, 0.1], [3, 0, 0], 0),
        # Example 3: initial_probs=[0.3, 0.3, 0.4], samples voted [2, 2, 1], true=2
        ([0.3, 0.3, 0.4], [1, 1, 1], 2),
        # Example 4: initial_probs=[0.1, 0.7, 0.2], samples voted [1, 1, 1], true=1
        ([0.1, 0.7, 0.2], [0, 3, 0], 1),
        # Example 5: initial_probs=[0.4, 0.4, 0.2], samples voted [0, 1, 0], true=0
        ([0.4, 0.4, 0.2], [2, 1, 0], 0),
    ]
    
    # --- Train BayesVPGM ---
    print("### STAGE 3: Training BayesVPGM ###\n")
    optimal_lambda = vpgm.train_bayes_vpgm(dev_data, beta=1.0)
    
    # --- Make calibrated prediction ---
    print("\n### STAGE 4: Calibrated Prediction ###\n")
    
    question = "Which material is the best electrical conductor?"
    options = ["Copper wire", "Plastic rod", "Wooden stick"]
    context_data = "Electrical conductivity depends on the material's ability to allow electrons to flow freely."
    
    # Get calibrated predictions
    calibrated_probs = vpgm.predict_bayes_vpgm(
        question=question,
        options=options,
        context_data=context_data,
        num_samples=3
    )
    
    print("\n" + "=" * 80)
    print("RESULTS: BayesVPGM Calibrated Predictions")
    print("=" * 80)
    print(f"\nQuestion: {question}\n")
    print("Calibrated Probability Distribution:")
    for option, prob in calibrated_probs.items():
        print(f"  {option}: {prob:.4f}")
    
    best_answer = max(calibrated_probs, key=calibrated_probs.get)
    print(f"\nPredicted Answer: {best_answer}")
    print(f"Confidence: {calibrated_probs[best_answer]:.2%}")


def example_comparison():
    """
    Compares standard vPGM vs BayesVPGM on the same question.
    """
    print("\n\n" + "=" * 80)
    print("EXAMPLE 3: Comparing vPGM and BayesVPGM")
    print("=" * 80)
    
    vpgm = VPGM_System()
    
    # Structure discovery
    print("\n### Structure Discovery ###\n")
    vpgm.discover_structure(
        task_description="Answer multiple choice science questions accurately.",
        context="Scientific reasoning with multiple choice answers.",
        input_output_pairs="Various science examples...",
        constraints="Maximum 4 latent variables."
    )
    
    # Train BayesVPGM (using simulated data)
    print("\n### Training BayesVPGM ###\n")
    dev_data = [
        ([0.3, 0.5, 0.2], [1, 2, 0], 1),
        ([0.6, 0.2, 0.2], [3, 0, 0], 0),
        ([0.2, 0.3, 0.5], [0, 1, 2], 2),
    ]
    vpgm.train_bayes_vpgm(dev_data, beta=1.0)
    
    # Test question
    question = "What is the primary source of energy for Earth?"
    options = ["The Moon", "The Sun", "Earth's core"]
    context_data = "Energy sources for Earth include solar radiation, geothermal heat, and tidal forces."
    
    # Standard vPGM prediction
    print("\n### Standard vPGM Prediction ###\n")
    standard_probs, _ = vpgm.predict(question, options, context_data, num_samples=3)
    
    # BayesVPGM prediction
    print("\n### BayesVPGM Calibrated Prediction ###\n")
    calibrated_probs = vpgm.predict_bayes_vpgm(question, options, context_data, num_samples=3)
    
    # Comparison
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)
    print(f"\nQuestion: {question}\n")
    print(f"{'Option':<30} {'Standard vPGM':<20} {'BayesVPGM':<20}")
    print("-" * 70)
    for option in options:
        print(f"{option:<30} {standard_probs[option]:<20.4f} {calibrated_probs[option]:<20.4f}")
    
    print("\n" + "-" * 70)
    standard_best = max(standard_probs, key=standard_probs.get)
    bayes_best = max(calibrated_probs, key=calibrated_probs.get)
    print(f"Standard vPGM prediction: {standard_best} ({standard_probs[standard_best]:.2%})")
    print(f"BayesVPGM prediction: {bayes_best} ({calibrated_probs[bayes_best]:.2%})")


if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════════════════╗
    ║                                                                          ║
    ║              vPGM: Verbalized Probabilistic Graphical Modeling           ║
    ║                                                                          ║
    ║  Implementation based on arXiv:2406.05516v3                              ║
    ║                                                                          ║
    ╚══════════════════════════════════════════════════════════════════════════╝
    """)
    
    print("\nThis script demonstrates three usage examples:")
    print("  1. Basic vPGM usage")
    print("  2. BayesVPGM with calibration")
    print("  3. Comparison between vPGM and BayesVPGM")
    print("\nNote: Make sure OPENAI_API_KEY is set in your environment variables.\n")
    
    # Uncomment the example you want to run:
    
    # Example 1: Basic vPGM
    # example_basic_vpgm()
    
    # Example 2: BayesVPGM with calibration
    # example_bayes_vpgm()
    
    # Example 3: Comparison
    # example_comparison()
    
    print("\n" + "=" * 80)
    print("To run an example, uncomment the corresponding function call in main.py")
    print("=" * 80)
