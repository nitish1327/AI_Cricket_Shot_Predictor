# Cricket Shot Detection - Model Training Guide

## Overview
This guide explains how to train a deep learning model for cricket shot classification using your dataset.

## Dataset Structure
- **10 Classes**: cover, defense, flick, hook, late_cut, lofted, pull, square_cut, straight, sweep
- **Total Samples**: 1,750 (1,250 train + 250 validation + 250 test)
- **Split**: Train/Val/Test folders with class subfolders

## Prerequisites
```
tensorflow >= 2.10
keras >= 2.10
numpy
pillow
matplotlib
scikit-learn
```

## Steps to Train the Model

### 1. Setup Environment
```bash
# Create a virtual environment
python -m venv cricket_env

# Activate it
# Windows:
cricket_env\Scripts\activate
# Mac/Linux:
source cricket_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation
- Images are organized in `datasets/cricketshot/train/`, `val/`, and `test/` folders
- Each folder contains class subfolders with images
- The script will automatically load and preprocess images

### 3. Train the Model
```bash
python train_model.py
```

This will:
- Load and preprocess images (resize to 224x224)
- Normalize pixel values
- Build a CNN model (or transfer learning model)
- Train on the training set
- Validate on the validation set
- Save the trained model

### 4. Evaluate the Model
```bash
python evaluate_model.py
```

This will:
- Load the trained model
- Evaluate on test set
- Generate classification report
- Create confusion matrix visualization

### 5. Make Predictions
```bash
python predict.py --image_path <path_to_image>
```

## Model Options

### Option 1: Custom CNN (Faster, Less Accurate)
- Build from scratch
- Faster training
- Lower accuracy but suitable for quick prototypes

### Option 2: Transfer Learning (Slower, More Accurate) - RECOMMENDED
- Use pre-trained ImageNet weights (MobileNetV2, ResNet50, EfficientNet)
- Fine-tune on your dataset
- Much better accuracy with reasonable training time

### Option 3: Advanced Transfer Learning
- Use larger models (VGG16, ResNet152, EfficientNetB5)
- Requires more GPU memory
- Best accuracy

## Expected Performance
With transfer learning and proper training:
- Training Accuracy: 85-95%
- Validation Accuracy: 80-90%
- Test Accuracy: 75-85%

## Next Steps
1. Install dependencies using `requirements.txt`
2. Run `train_model.py` to start training
3. Monitor training progress in logs
4. Evaluate using `evaluate_model.py`
5. Use `predict.py` for predictions on new images
