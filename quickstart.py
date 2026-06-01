"""
Cricket Shot Classification - Quick Start
Run this script to train, evaluate, and test the model
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(cmd, description):
    """Run a command and return success status"""
    print("\n" + "="*70)
    print(f">> {description}")
    print("="*70)
    try:
        result = subprocess.run(cmd, check=True, cwd=os.getcwd())
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {description} failed!")
        return False

def main():
    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║         Cricket Shot Classification - Quick Start Setup           ║
    ║                                                                    ║
    ║  This script will guide you through:                              ║
    ║  1. Installing dependencies                                       ║
    ║  2. Training the model                                            ║
    ║  3. Evaluating the model                                          ║
    ║  4. Testing predictions                                           ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    # Step 1: Install dependencies
    if not run_command(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        "Installing dependencies"
    ):
        print("[ERROR] Failed to install dependencies. Please install manually:")
        print("  pip install -r requirements.txt")
        return False
    
    # Step 2: Train model
    print("\n[INFO] Ready to train the model?")
    response = input("Start training? (yes/no): ").lower().strip()
    
    if response in ['yes', 'y']:
        if not run_command(
            [sys.executable, "train_model.py"],
            "Training model on cricket shot dataset"
        ):
            print("[ERROR] Training failed")
            return False
    else:
        print("[INFO] Skipping training")
    
    # Step 3: Evaluate model
    print("\n[INFO] Ready to evaluate the model?")
    response = input("Start evaluation? (yes/no): ").lower().strip()
    
    if response in ['yes', 'y']:
        if not run_command(
            [sys.executable, "evaluate_model.py"],
            "Evaluating model on test set"
        ):
            print("[ERROR] Evaluation failed")
            return False
    else:
        print("[INFO] Skipping evaluation")
    
    # Step 4: Test prediction
    print("\n[INFO] Ready to test predictions?")
    response = input("Test predictions? (yes/no): ").lower().strip()
    
    if response in ['yes', 'y']:
        # Find a sample image
        test_dir = Path("datasets/cricketshot/test")
        sample_images = list(test_dir.rglob("*.jpg")) + list(test_dir.rglob("*.png"))
        
        if sample_images:
            sample_image = sample_images[0]
            print(f"\n[INFO] Using sample image: {sample_image}")
            
            if not run_command(
                [sys.executable, "predict.py", "--image", str(sample_image)],
                f"Testing prediction on {sample_image.name}"
            ):
                print("[ERROR] Prediction failed")
                return False
        else:
            print("[WARNING] No test images found")
    else:
        print("[INFO] Skipping prediction test")
    
    print("""
    
    ╔════════════════════════════════════════════════════════════════════╗
    ║                    Setup Complete!                                ║
    ║                                                                    ║
    ║  Next Steps:                                                       ║
    ║  1. Trained model saved in: models/                               ║
    ║  2. Results saved in: results/                                    ║
    ║  3. To make predictions:                                          ║
    ║     python predict.py --image <image_path>                        ║
    ║  4. To retrain with different settings, edit CONFIG in:           ║
    ║     train_model.py                                                ║
    ║                                                                    ║
    ║  For more details, see TRAINING_GUIDE.md                          ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
