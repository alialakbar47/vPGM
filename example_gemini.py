#
# example_gemini.py
#
# Example specifically demonstrating vPGM with Google Gemini models
#

import os
from vpgm_system import VPGM_System


def main():
    """
    Demonstrates vPGM using Google Gemini models.
    Shows how to explicitly specify Gemini provider and models.
    """
    
    # Check for Gemini API key
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not gemini_key:
        print("ERROR: Gemini API key not set")
        print("\nSet your API key:")
        print("  PowerShell: $env:GEMINI_API_KEY='your-key'")
        print("  Or:         $env:GOOGLE_API_KEY='your-key'")
        print("\nGet your key from: https://ai.google.dev/")
        return
    
    print("="*70)
    print("vPGM with Google Gemini Example")
    print("="*70)
    
    # Method 1: Auto-detection (will use Gemini if key is set)
    print("\n### Method 1: Auto-detection ###\n")
    vpgm_auto = VPGM_System()
    print(f"Provider: {vpgm_auto.provider}")
    print(f"Discovery model: {vpgm_auto.discovery_model}")
    print(f"Inference model: {vpgm_auto.inference_model}")
    
    # Method 2: Explicit Gemini provider with default models
    print("\n### Method 2: Explicit provider with defaults ###\n")
    vpgm = VPGM_System(provider="gemini")
    print(f"Provider: {vpgm.provider}")
    print(f"Discovery model: {vpgm.discovery_model}")
    print(f"Inference model: {vpgm.inference_model}")
    
    # Method 3: Explicit Gemini provider with custom models
    print("\n### Method 3: Custom Gemini models ###\n")
    vpgm_custom = VPGM_System(
        provider="gemini",
        discovery_model="gemini-1.5-pro",
        inference_model="gemini-1.5-flash",
        temperature=0.2
    )
    print(f"Provider: {vpgm_custom.provider}")
    print(f"Discovery model: {vpgm_custom.discovery_model}")
    print(f"Inference model: {vpgm_custom.inference_model}")
    
    # Now let's run a full example with Gemini
    print("\n" + "="*70)
    print("Running vPGM with Gemini")
    print("="*70)
    
    # Structure Discovery
    print("\n[1/2] Discovering PGM structure...")
    vpgm.discover_structure(
        task_description="Determine the correct answer for general knowledge questions",
        context="Multiple choice questions with factual answers",
        input_output_pairs="Examples of questions and their correct answers",
        constraints="Use at most 4 latent variables to model the reasoning process"
    )
    
    # Make a prediction
    print("\n[2/2] Making a prediction...")
    
    question = "What is the capital of France?"
    options = [
        "London",
        "Paris",
        "Berlin",
        "Rome"
    ]
    context = "Geography question about European capitals"
    
    probs, _ = vpgm.predict(
        question=question,
        options=options,
        context_data=context,
        num_samples=3
    )
    
    # Display results
    print("\n" + "="*70)
    print("RESULTS (using Gemini)")
    print("="*70)
    print(f"\nQuestion: {question}\n")
    
    for option, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(prob * 40)
        print(f"{prob:.2%}  {bar} {option}")
    
    best = max(probs, key=probs.get)
    print(f"\nBest Answer: {best}")
    print(f"Confidence: {probs[best]:.2%}")
    print("="*70)
    
    print("\n✓ Successfully used Google Gemini for vPGM!")
    print("\nAvailable Gemini models:")
    print("  - gemini-1.5-pro      (most capable, for structure discovery)")
    print("  - gemini-1.5-flash    (fast and efficient, for inference)")
    print("  - gemini-1.0-pro      (older but stable)")


if __name__ == "__main__":
    main()
