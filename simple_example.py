#
# simple_example.py
#
# Minimal example to get started with vPGM quickly
#

import os
from vpgm_system import VPGM_System


def main():
    """
    Minimal working example of vPGM.
    This is the simplest way to use the system.
    Works with both OpenAI and Google Gemini.
    """
    
    # Check API keys
    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    
    if not openai_key and not gemini_key:
        print("ERROR: Please set an API key")
        print("\nFor OpenAI:")
        print("  PowerShell: $env:OPENAI_API_KEY='your-key'")
        print("\nFor Gemini:")
        print("  PowerShell: $env:GEMINI_API_KEY='your-key'")
        return
    
    print("="*60)
    print("Simple vPGM Example")
    print("="*60)
    
    # Step 1: Create the system (auto-detects provider)
    print("\n[1/3] Creating vPGM system...")
    vpgm = VPGM_System()
    print(f"Using provider: {vpgm.provider}")
    print(f"Discovery model: {vpgm.discovery_model}")
    print(f"Inference model: {vpgm.inference_model}")
    
    # Step 2: Discover structure (do this once per task type)
    print("\n[2/3] Discovering PGM structure...")
    vpgm.discover_structure(
        task_description="Answer science questions correctly",
        context="Multiple choice science questions",
        input_output_pairs="Examples of science Q&A",
        constraints="Use 4 or fewer latent variables"
    )
    
    # Step 3: Make a prediction
    print("\n[3/3] Making a prediction...")
    
    question = "What do plants need to grow?"
    options = [
        "Sunlight, water, and nutrients",
        "Only water",
        "Only darkness"
    ]
    context = "Basic plant biology question"
    
    probs, _ = vpgm.predict(
        question=question,
        options=options,
        context_data=context,
        num_samples=3
    )
    
    # Display results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"\nQuestion: {question}\n")
    
    for option, prob in probs.items():
        print(f"{prob:.2%}  {option}")
    
    best = max(probs, key=probs.get)
    print(f"\nBest Answer: {best}")
    print("="*60)


if __name__ == "__main__":
    main()
