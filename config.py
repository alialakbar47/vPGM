#
# config.py
#
# Configuration management for vPGM system
#

import os
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()


class VPGMConfig:
    """
    Configuration class for vPGM system.
    Loads settings from environment variables with sensible defaults.
    Supports both OpenAI and Google Gemini providers.
    """
    
    # API Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    
    # Provider Selection (auto, openai, or gemini)
    PROVIDER = os.getenv("VPGM_PROVIDER", "auto")
    
    # Model Configuration - OpenAI defaults
    OPENAI_DISCOVERY_MODEL = os.getenv("VPGM_OPENAI_DISCOVERY_MODEL", "gpt-4-turbo")
    OPENAI_INFERENCE_MODEL = os.getenv("VPGM_OPENAI_INFERENCE_MODEL", "gpt-3.5-turbo-1106")
    
    # Model Configuration - Gemini defaults
    GEMINI_DISCOVERY_MODEL = os.getenv("VPGM_GEMINI_DISCOVERY_MODEL", "gemini-1.5-pro")
    GEMINI_INFERENCE_MODEL = os.getenv("VPGM_GEMINI_INFERENCE_MODEL", "gemini-1.5-flash")
    
    # General model config (used when provider is specified)
    DISCOVERY_MODEL = os.getenv("VPGM_DISCOVERY_MODEL", "gpt-4-turbo")
    INFERENCE_MODEL = os.getenv("VPGM_INFERENCE_MODEL", "gpt-3.5-turbo-1106")
    
    # LLM Parameters
    TEMPERATURE = float(os.getenv("VPGM_TEMPERATURE", "0.2"))
    
    # Sampling Configuration
    NUM_SAMPLES = int(os.getenv("VPGM_NUM_SAMPLES", "3"))
    
    # BayesVPGM Configuration
    BAYES_BETA = float(os.getenv("VPGM_BAYES_BETA", "1.0"))
    
    # Retry Configuration
    MAX_RETRIES = int(os.getenv("VPGM_MAX_RETRIES", "3"))
    
    @classmethod
    def validate(cls):
        """
        Validates that required configuration is present.
        
        Raises:
            ValueError: If required configuration is missing
        """
        if not cls.OPENAI_API_KEY and not cls.GEMINI_API_KEY:
            raise ValueError(
                "No API key found. Please set one of:\n"
                "  - OPENAI_API_KEY for OpenAI models\n"
                "  - GEMINI_API_KEY or GOOGLE_API_KEY for Google Gemini models\n"
                "\nExample (PowerShell):\n"
                "  $env:OPENAI_API_KEY='your-key'\n"
                "  $env:GEMINI_API_KEY='your-key'"
            )
    
    @classmethod
    def get_config_dict(cls):
        """
        Returns configuration as a dictionary.
        
        Returns:
            dict: Configuration parameters
        """
        return {
            "provider": cls.PROVIDER,
            "openai_discovery_model": cls.OPENAI_DISCOVERY_MODEL,
            "openai_inference_model": cls.OPENAI_INFERENCE_MODEL,
            "gemini_discovery_model": cls.GEMINI_DISCOVERY_MODEL,
            "gemini_inference_model": cls.GEMINI_INFERENCE_MODEL,
            "discovery_model": cls.DISCOVERY_MODEL,
            "inference_model": cls.INFERENCE_MODEL,
            "temperature": cls.TEMPERATURE,
            "num_samples": cls.NUM_SAMPLES,
            "bayes_beta": cls.BAYES_BETA,
            "max_retries": cls.MAX_RETRIES,
        }
    
    @classmethod
    def print_config(cls):
        """Prints current configuration (without API keys)."""
        print("=" * 60)
        print("vPGM Configuration")
        print("=" * 60)
        print(f"Provider: {cls.PROVIDER}")
        print(f"\nOpenAI Models:")
        print(f"  Discovery: {cls.OPENAI_DISCOVERY_MODEL}")
        print(f"  Inference: {cls.OPENAI_INFERENCE_MODEL}")
        print(f"\nGemini Models:")
        print(f"  Discovery: {cls.GEMINI_DISCOVERY_MODEL}")
        print(f"  Inference: {cls.GEMINI_INFERENCE_MODEL}")
        print(f"\nGeneral Settings:")
        print(f"  Temperature: {cls.TEMPERATURE}")
        print(f"  Number of Samples: {cls.NUM_SAMPLES}")
        print(f"  BayesVPGM Beta: {cls.BAYES_BETA}")
        print(f"  Max Retries: {cls.MAX_RETRIES}")
        print(f"\nAPI Keys:")
        print(f"  OpenAI: {'✓ Set' if cls.OPENAI_API_KEY else '✗ Not Set'}")
        print(f"  Gemini: {'✓ Set' if cls.GEMINI_API_KEY else '✗ Not Set'}")
        print("=" * 60)
