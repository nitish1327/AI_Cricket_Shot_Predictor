# Cricket Shot Detection Model - Complete Setup Guide

## 🏏 Project Overview

This project trains a deep learning model to classify cricket shots into 10 different types:
- **Cover Drive** - Defensive shot to the off side
- **Defense Shot** - Protecting the stumps  
- **Flick Shot** - Wrist-based shot to leg side
- **Hook Shot** - Short pitch pulled shot
- **Late Cut** - Cut shot played late
- **Lofted Drive** - Aggressive elevated shot
- **Pull Shot** - Horizontal short pitch shot
- **Square Cut** - Cut shot to the square
- **Straight Drive** - Attacking shot down the pitch
- **Sweep Shot** - Horizontal leg-side shot

## 📊 Dataset

- **Total Samples**: 1,750 images
- **Train/Val/Test Split**: 1,250 / 250 / 250
- **Classes**: 10 cricket shots
- **Format**: RGB images in organized folders
- **Location**: `datasets/cricketshot/`

## 🚀 Quick Start

### Option 1: Automatic Setup (Recommended)
```bash
python quickstart.py
```
This will guide you through:
1. Installing dependencies
2. Training the model
3. Evaluating on test set
4. Testing predictions

### Option 2: Manual Setup

#### Step 1: Create Virtual Environment
```bash
# Windows
python -m venv cricket_env
cricket_env\Scripts\activate

# Mac/Linux
python -m venv cricket_env
source cricket_env/bin/activate
```

#### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

#### Step 3: Train Model
```bash
python train_model.py
```

Expected output:
- Training logs and progress
- Best model saved in `models/`
- Training history plot in `logs/`

#### Step 4: Evaluate Model
```bash
python evaluate_model.py
```

Generates:
- Confusion matrix visualization
- Classification report (JSON)
- Per-class accuracy metrics
- All saved in `results/`

#### Step 5: Make Predictions
```bash
# Single image prediction
python predict.py --image path/to/image.jpg

# With visualization saved
python predict.py --image path/to/image.jpg --save output.png

# Using specific model
python predict.py --image path/to/image.jpg --model models/specific_model.h5
```

## 📁 Project Structure

```
AI_Cricket_Shot_Detection/
├── datasets/
│   ├── cricket-shot/          # Dataset metadata
│   │   ├── README.md
│   │   └── class_mapping.json
│   └── cricketshot/           # Main dataset
│       ├── train/
│       ├── val/
│       └── test/
├── models/                     # Trained models saved here
├── results/                    # Evaluation results
├── logs/                       # Training logs and plots
├── train_model.py             # Training script
├── evaluate_model.py          # Evaluation script
├── predict.py                 # Prediction script
├── quickstart.py              # Automated setup
├── requirements.txt           # Dependencies
├── TRAINING_GUIDE.md          # Detailed training guide
└── README.md                  # This file
```

## 🔧 Model Architecture

The model uses **Transfer Learning** with MobileNetV2:

```
Input (224x224x3)
    ↓
MobileNetV2 (Pre-trained on ImageNet)
    ↓
Global Average Pooling
    ↓
Dense(512, ReLU) + Dropout(0.5)
    ↓
Dense(256, ReLU) + Dropout(0.3)
    ↓
Dense(10, Softmax) → 10 Cricket Shot Classes
```

**Why MobileNetV2?**
- ✅ Lightweight and fast
- ✅ Pre-trained weights accelerate learning
- ✅ Excellent accuracy-speed trade-off
- ✅ Suitable for production deployment

## ⚙️ Configuration

Edit `CONFIG` in `train_model.py` to customize:

```python
CONFIG = {
    'IMG_HEIGHT': 224,          # Input image height
    'IMG_WIDTH': 224,           # Input image width
    'BATCH_SIZE': 32,           # Training batch size
    'EPOCHS': 50,               # Number of epochs
    'LEARNING_RATE': 0.001,     # Optimizer learning rate
}
```

## 📈 Expected Performance

| Metric | Expected Range |
|--------|-----------------|
| Training Accuracy | 85-95% |
| Validation Accuracy | 80-90% |
| Test Accuracy | 75-85% |
| Training Time | 20-40 min (GPU) / 2-4 hrs (CPU) |

*Times depend on your hardware and dataset size*

## 🎯 How It Works

### Data Pipeline
1. Images loaded from class folders
2. Resized to 224×224 pixels
3. Normalized (0-1 range)
4. Data augmentation applied to training set
5. Batched for efficient processing

### Training Process
1. **Initialization**: Load pre-trained MobileNetV2 weights
2. **Fine-tuning**: Train custom layers on cricket data
3. **Monitoring**: 
   - Track training/validation accuracy
   - Early stopping if no improvement
   - Learning rate reduction on plateau
4. **Checkpointing**: Save best model automatically
5. **Evaluation**: Test on unseen test set

### Prediction Pipeline
1. Load trained model
2. Preprocess new image
3. Forward pass through network
4. Get class probabilities
5. Return top-k predictions with confidence scores

## 🔍 Understanding Results

### Confusion Matrix
- **Diagonal**: Correct predictions
- **Off-diagonal**: Misclassifications
- **Color intensity**: Number of samples

### Classification Report
- **Precision**: Of predicted shots, how many are correct
- **Recall**: Of actual shots, how many are predicted
- **F1-Score**: Harmonic mean of precision and recall

### Per-Class Accuracy
Individual performance for each cricket shot type

## 💡 Tips & Troubleshooting

### Training Issues

**Issue**: Out of memory error
- Solution: Reduce `BATCH_SIZE` to 16 or 8

**Issue**: Very slow training on CPU
- Solution: Use GPU (NVIDIA CUDA compatible)
- Check: `python -c "import tensorflow as tf; print(tf.config.list_physical_devices())"`

**Issue**: Model not improving
- Solution: Increase `EPOCHS`, check data quality

### Prediction Issues

**Issue**: Low accuracy predictions
- Solution: Ensure image is clear and similar to training data
- Try: Multiple images to verify model

**Issue**: Model not found
- Solution: Ensure model has been trained and saved in `models/`

### Data Issues

**Issue**: Incorrect class counts
- Solution: Verify folder structure matches docs
- Check: `datasets/cricketshot/{train,val,test}/{class_name}/`

## 🚀 Advanced Usage

### Custom Model
Edit `build_model()` in `train_model.py`:
```python
# Use different pre-trained model
base_model = tf.keras.applications.ResNet50(weights='imagenet')
# or
base_model = tf.keras.applications.EfficientNetB3(weights='imagenet')
```

### Batch Prediction
```python
from predict import CricketShotPredictor
predictor = CricketShotPredictor()
for image_path in image_paths:
    results = predictor.predict(image_path)
    print(results)
```

### Export Model Formats
```python
# SavedModel format (recommended)
model.save('cricket_shot_model_savedmodel')

# TFLite for mobile
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
```

## 📚 Dependencies

See `requirements.txt` for complete list:
- TensorFlow 2.10+
- Keras
- NumPy
- Pillow (image processing)
- Matplotlib (visualization)
- scikit-learn (metrics)
- OpenCV (optional)

## 📝 License

This project uses Apache 2.0 licensed dataset. See `datasets/cricket-shot/README.md`

## 🤝 Contributing

To improve the model:
1. Collect more diverse cricket shot images
2. Try different model architectures
3. Experiment with augmentation techniques
4. Fine-tune hyperparameters

## ❓ FAQ

**Q: Can I use this for video inference?**
A: Yes, extract frames and process each with `predict.py`

**Q: How do I improve accuracy?**
A: Get more training data, try larger models, experiment with augmentation

**Q: Can this run on edge devices?**
A: Yes, convert to TFLite format for mobile/edge devices

**Q: What if I have different image sizes?**
A: Model will resize, but 224×224 is optimized

## 📞 Support

For issues:
1. Check `TRAINING_GUIDE.md` for detailed info
2. Review error messages carefully
3. Check TensorFlow documentation
4. Ensure dependencies are correctly installed

---

**Ready to start?** Run: `python quickstart.py`
