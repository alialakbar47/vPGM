#
# setup_guide.py
#
# Interactive setup guide for vPGM
#

import os
import sys


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✓ Python version: {version.major}.{version.minor}.{version.micro}")
    return True


def check_dependencies():
    """Check if required packages are installed."""
    packages = {
        'openai': 'openai',
        'numpy': 'numpy',
        'scipy': 'scipy',
        'dotenv': 'python-dotenv (optional)'
    }
    
    all_installed = True
    print("\nChecking dependencies:")
    
    for module, package in packages.items():
        try:
            __import__(module)
            print(f"  ✓ {package}")
        except ImportError:
            if module == 'dotenv':
                print(f"  ⚠ {package} - optional")
            else:
                print(f"  ❌ {package}")
                all_installed = False
    
    return all_installed


def check_api_key():
    """Check if OpenAI API key is set."""
    api_key = os.getenv("OPENAI_API_KEY")
    
    if api_key:
        print(f"\n✓ OPENAI_API_KEY is set (length: {len(api_key)})")
        return True
    else:
        print("\n❌ OPENAI_API_KEY is not set")
        return False


def print_setup_instructions():
    """Print setup instructions."""
    print("\n" + "="*70)
    print("SETUP INSTRUCTIONS")
    print("="*70)
    
    print("\n1. Install Dependencies:")
    print("   pip install -r requirements.txt")
    
    print("\n2. Set API Key:")
    print("   PowerShell:")
    print("     $env:OPENAI_API_KEY='your-api-key-here'")
    print("   ")
    print("   Or create a .env file:")
    print("     Copy .env.example to .env")
    print("     Edit .env and add your API key")
    
    print("\n3. Test Installation:")
    print("   python test_vpgm.py")
    
    print("\n4. Run Example:")
    print("   python simple_example.py")
    
    print("\n" + "="*70)


def interactive_setup():
    """Interactive setup wizard."""
    print("\n" + "="*70)
    print("vPGM SETUP WIZARD")
    print("="*70)
    
    # Step 1: Check Python
    print("\n[Step 1/4] Checking Python version...")
    if not check_python_version():
        print("\n⚠ Please upgrade Python to 3.8 or higher")
        return False
    
    # Step 2: Check dependencies
    print("\n[Step 2/4] Checking dependencies...")
    deps_installed = check_dependencies()
    
    if not deps_installed:
        print("\n⚠ Missing dependencies. Install them with:")
        print("   pip install -r requirements.txt")
        
        response = input("\nWould you like to install them now? (y/n): ").lower()
        if response == 'y':
            print("\nRunning: pip install -r requirements.txt")
            os.system("pip install -r requirements.txt")
            print("\n✓ Dependencies installed")
        else:
            print("\n⚠ Please install dependencies manually")
            return False
    
    # Step 3: Check API key
    print("\n[Step 3/4] Checking API key...")
    if not check_api_key():
        print("\n⚠ API key not set.")
        print("\nYou have two options:")
        print("  1. Set environment variable: $env:OPENAI_API_KEY='your-key'")
        print("  2. Create a .env file with: OPENAI_API_KEY=your-key")
        
        response = input("\nDo you want to create a .env file now? (y/n): ").lower()
        if response == 'y':
            api_key = input("Enter your OpenAI API key: ").strip()
            with open('.env', 'w') as f:
                f.write(f"OPENAI_API_KEY={api_key}\n")
            print("\n✓ .env file created")
            print("⚠ Note: Restart your script to load the .env file")
        else:
            print("\n⚠ Please set API key manually")
            return False
    
    # Step 4: Ready
    print("\n[Step 4/4] Setup complete!")
    print("\n" + "="*70)
    print("✓ All checks passed! You're ready to use vPGM.")
    print("="*70)
    
    print("\nNext steps:")
    print("  1. Run test: python test_vpgm.py")
    print("  2. Try simple example: python simple_example.py")
    print("  3. Read docs: README.md or QUICKSTART.md")
    
    return True


def main():
    """Main setup function."""
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                                                                      ║
    ║         vPGM Setup Guide                                             ║
    ║         Verbalized Probabilistic Graphical Modeling                  ║
    ║                                                                      ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    response = input("Would you like to run the interactive setup wizard? (y/n): ").lower()
    
    if response == 'y':
        success = interactive_setup()
        if not success:
            print("\n⚠ Setup incomplete. Please follow the instructions above.")
    else:
        print_setup_instructions()
    
    print("\n" + "="*70)
    print("For help, see README.md or QUICKSTART.md")
    print("="*70)


if __name__ == "__main__":
    main()
