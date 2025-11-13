#
# test_vpgm.py
#
# Simple test script to verify vPGM installation and basic functionality
#

import sys
import os


def test_imports():
    """Test that all required packages can be imported."""
    print("Testing imports...")
    
    try:
        import numpy as np
        print("  ✓ numpy imported successfully")
    except ImportError as e:
        print(f"  ✗ numpy import failed: {e}")
        return False
    
    try:
        from openai import OpenAI
        print("  ✓ openai imported successfully")
    except ImportError as e:
        print(f"  ✗ openai import failed: {e}")
        return False
    
    try:
        from scipy.optimize import minimize
        print("  ✓ scipy imported successfully")
    except ImportError as e:
        print(f"  ✗ scipy import failed: {e}")
        return False
    
    return True


def test_vpgm_system():
    """Test that VPGM_System can be instantiated."""
    print("\nTesting VPGM_System class...")
    
    try:
        from vpgm_system import VPGM_System
        print("  ✓ VPGM_System imported successfully")
    except ImportError as e:
        print(f"  ✗ VPGM_System import failed: {e}")
        return False
    
    try:
        # Try to instantiate without API key (should work, but won't make calls)
        vpgm = VPGM_System()
        print("  ✓ VPGM_System instantiated successfully")
    except Exception as e:
        print(f"  ✗ VPGM_System instantiation failed: {e}")
        return False
    
    return True


def test_api_key():
    """Test that at least one API key is configured."""
    print("\nTesting API key configuration...")
    
    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    
    if openai_key:
        print(f"  ✓ OPENAI_API_KEY is set (length: {len(openai_key)})")
    else:
        print("  ⚠ OPENAI_API_KEY is not set")
    
    if gemini_key:
        print(f"  ✓ GEMINI_API_KEY is set (length: {len(gemini_key)})")
    else:
        print("  ⚠ GEMINI_API_KEY is not set")
    
    if openai_key or gemini_key:
        print("  ✓ At least one API key is configured")
        return True
    else:
        print("  ⚠ No API keys found")
        print("    Set one of:")
        print("      $env:OPENAI_API_KEY='your-key' (PowerShell)")
        print("      $env:GEMINI_API_KEY='your-key' (PowerShell)")
        print("    or create a .env file")
        return False


def test_config():
    """Test configuration module."""
    print("\nTesting configuration...")
    
    try:
        from config import VPGMConfig
        print("  ✓ VPGMConfig imported successfully")
        
        # Print config without validation (API key might not be set)
        config = VPGMConfig.get_config_dict()
        print(f"  ✓ Configuration loaded:")
        for key, value in config.items():
            print(f"      {key}: {value}")
        
        return True
    except ImportError as e:
        print(f"  ⚠ Config import failed (optional): {e}")
        return True  # Config is optional
    except Exception as e:
        print(f"  ✗ Config test failed: {e}")
        return False


def run_all_tests():
    """Run all tests and report results."""
    print("=" * 70)
    print("vPGM Installation Test")
    print("=" * 70)
    
    results = {
        "Imports": test_imports(),
        "VPGM_System": test_vpgm_system(),
        "API Key": test_api_key(),
        "Configuration": test_config(),
    }
    
    print("\n" + "=" * 70)
    print("Test Results Summary")
    print("=" * 70)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:<20} {status}")
    
    all_critical_passed = results["Imports"] and results["VPGM_System"]
    
    print("\n" + "=" * 70)
    if all_critical_passed:
        print("✓ All critical tests passed!")
        if not results["API Key"]:
            print("⚠ Note: API key not set. You won't be able to make LLM calls.")
        print("\nYou're ready to use vPGM!")
    else:
        print("✗ Some critical tests failed.")
        print("Please install missing dependencies: pip install -r requirements.txt")
    print("=" * 70)
    
    return all_critical_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
