#
# compare_providers.py
#
# Compare OpenAI GPT vs Google Gemini for vPGM
#

import os
from vpgm_system import VPGM_System


def main():
    """
    Compares vPGM results using OpenAI GPT vs Google Gemini.
    Requires both API keys to be set.
    """
    
    # Check API keys
    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    
    if not openai_key or not gemini_key:
        print("ERROR: Both API keys required for comparison")
        print("\nPlease set:")
        if not openai_key:
            print("  $env:OPENAI_API_KEY='your-openai-key'")
        if not gemini_key:
            print("  $env:GEMINI_API_KEY='your-gemini-key'")
        print("\nTo run with just one provider, use simple_example.py instead.")
        return
    
    print("="*80)
    print("vPGM Provider Comparison: OpenAI GPT vs Google Gemini")
    print("="*80)
    
    # Test question
    question = "Which planet is known as the Red Planet?"
    options = [
        "Mars",
        "Venus",
        "Jupiter",
        "Saturn"
    ]
    context = "Astronomy question about planet characteristics"
    
    print(f"\nTest Question: {question}")
    print(f"Options: {', '.join(options)}")
    
    # Initialize both systems
    print("\n" + "-"*80)
    print("Initializing Systems")
    print("-"*80)
    
    print("\n[1/2] Creating OpenAI system...")
    vpgm_openai = VPGM_System(provider="openai", temperature=0.2)
    print(f"  Provider: {vpgm_openai.provider}")
    print(f"  Discovery: {vpgm_openai.discovery_model}")
    print(f"  Inference: {vpgm_openai.inference_model}")
    
    print("\n[2/2] Creating Gemini system...")
    vpgm_gemini = VPGM_System(provider="gemini", temperature=0.2)
    print(f"  Provider: {vpgm_gemini.provider}")
    print(f"  Discovery: {vpgm_gemini.discovery_model}")
    print(f"  Inference: {vpgm_gemini.inference_model}")
    
    # Structure Discovery - OpenAI
    print("\n" + "-"*80)
    print("Structure Discovery")
    print("-"*80)
    
    task_desc = "Answer general knowledge questions accurately"
    task_context = "Multiple choice questions with factual answers"
    examples = "Examples of questions and correct answers"
    constraints = "Use at most 4 latent variables"
    
    print("\n[OpenAI] Discovering structure...")
    vpgm_openai.discover_structure(task_desc, task_context, examples, constraints)
    
    print("\n[Gemini] Discovering structure...")
    vpgm_gemini.discover_structure(task_desc, task_context, examples, constraints)
    
    # Make predictions
    print("\n" + "-"*80)
    print("Making Predictions")
    print("-"*80)
    
    print("\n[OpenAI] Running inference (3 samples)...")
    probs_openai, _ = vpgm_openai.predict(question, options, context, num_samples=3)
    
    print("\n[Gemini] Running inference (3 samples)...")
    probs_gemini, _ = vpgm_gemini.predict(question, options, context, num_samples=3)
    
    # Display comparison
    print("\n" + "="*80)
    print("RESULTS COMPARISON")
    print("="*80)
    
    print(f"\n{'Option':<20} {'OpenAI GPT':<20} {'Google Gemini':<20} {'Difference':<15}")
    print("-"*80)
    
    for option in options:
        openai_prob = probs_openai[option]
        gemini_prob = probs_gemini[option]
        diff = gemini_prob - openai_prob
        
        print(f"{option:<20} {openai_prob:<20.4f} {gemini_prob:<20.4f} {diff:+.4f}")
    
    print("-"*80)
    
    # Best predictions
    openai_best = max(probs_openai, key=probs_openai.get)
    gemini_best = max(probs_gemini, key=probs_gemini.get)
    
    print(f"\nOpenAI Prediction:  {openai_best} ({probs_openai[openai_best]:.2%} confidence)")
    print(f"Gemini Prediction:  {gemini_best} ({probs_gemini[gemini_best]:.2%} confidence)")
    
    if openai_best == gemini_best:
        print(f"\n✓ Both models agree on: {openai_best}")
    else:
        print(f"\n⚠ Models disagree: OpenAI chose '{openai_best}', Gemini chose '{gemini_best}'")
    
    # Visual comparison
    print("\n" + "-"*80)
    print("Visual Comparison")
    print("-"*80)
    
    print("\nOpenAI GPT:")
    for option in sorted(probs_openai, key=probs_openai.get, reverse=True):
        bar = "█" * int(probs_openai[option] * 40)
        print(f"  {probs_openai[option]:.2%}  {bar} {option}")
    
    print("\nGoogle Gemini:")
    for option in sorted(probs_gemini, key=probs_gemini.get, reverse=True):
        bar = "█" * int(probs_gemini[option] * 40)
        print(f"  {probs_gemini[option]:.2%}  {bar} {option}")
    
    print("\n" + "="*80)
    print("Comparison Notes:")
    print("="*80)
    print("• Both providers use the vPGM framework identically")
    print("• Differences arise from the underlying LLM reasoning")
    print("• OpenAI: GPT-4 for discovery, GPT-3.5 for inference")
    print("• Gemini: Gemini-1.5-Pro for discovery, Gemini-1.5-Flash for inference")
    print("• Results may vary due to model architecture and training differences")
    print("="*80)


if __name__ == "__main__":
    main()
