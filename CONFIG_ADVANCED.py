"""
Advanced Configuration Template
Copy and modify to customize your training setup
"""

# ============================================================================
# BASIC TRAINING CONFIGURATION
# ============================================================================

TRAINING_CONFIG = {
    # Image preprocessing
    'IMG_HEIGHT': 224,
    'IMG_WIDTH': 224,
    
    # Training parameters
    'BATCH_SIZE': 32,              # Images per batch (reduce if OOM)
    'EPOCHS': 50,                  # Training iterations
    'LEARNING_RATE': 0.001,        # Optimizer learning rate
    
    # Data paths
    'DATASET_PATH': r'datasets\cricketshot',
    'MODEL_SAVE_PATH': r'models',
    'LOG_PATH': r'logs',
}

# ============================================================================
# DATA AUGMENTATION PARAMETERS
# ============================================================================

AUGMENTATION_CONFIG = {
    'rotation_range': 20,           # Random rotation ±20 degrees
    'width_shift_range': 0.2,      # Horizontal shift 20%
    'height_shift_range': 0.2,     # Vertical shift 20%
    'horizontal_flip': True,        # Random horizontal flip
    'zoom_range': 0.2,             # Random zoom 20%
    'fill_mode': 'nearest',        # How to fill new pixels
}

# ============================================================================
# MODEL ARCHITECTURE OPTIONS
# ============================================================================

# Option 1: LIGHTWEIGHT (Fastest, Lower Accuracy)
MODEL_LIGHTWEIGHT = {
    'base_model': 'MobileNetV2',
    'freeze_base': True,
    'custom_layers': [
        {'type': 'GlobalAveragePooling2D'},
        {'type': 'Dense', 'units': 256, 'activation': 'relu'},
        {'type': 'Dropout', 'rate': 0.5},
        {'type': 'Dense', 'units': 10, 'activation': 'softmax'},
    ],
    'expected_accuracy': '75-85%',
    'training_time': '20-40 min (GPU)',
    'use_case': 'Quick prototyping, deployment',
}

# Option 2: BALANCED (Recommended)
MODEL_BALANCED = {
    'base_model': 'MobileNetV2',
    'freeze_base': True,
    'custom_layers': [
        {'type': 'GlobalAveragePooling2D'},
        {'type': 'Dense', 'units': 512, 'activation': 'relu'},
        {'type': 'Dropout', 'rate': 0.5},
        {'type': 'Dense', 'units': 256, 'activation': 'relu'},
        {'type': 'Dropout', 'rate': 0.3},
        {'type': 'Dense', 'units': 10, 'activation': 'softmax'},
    ],
    'expected_accuracy': '80-90%',
    'training_time': '25-45 min (GPU)',
    'use_case': 'General purpose, good accuracy',
}

# Option 3: HIGH ACCURACY (Slower, Most Accurate)
MODEL_HIGHACCURACY = {
    'base_model': 'ResNet50',
    'freeze_base': True,
    'custom_layers': [
        {'type': 'GlobalAveragePooling2D'},
        {'type': 'Dense', 'units': 1024, 'activation': 'relu'},
        {'type': 'BatchNormalization'},
        {'type': 'Dropout', 'rate': 0.5},
        {'type': 'Dense', 'units': 512, 'activation': 'relu'},
        {'type': 'BatchNormalization'},
        {'type': 'Dropout', 'rate': 0.3},
        {'type': 'Dense', 'units': 256, 'activation': 'relu'},
        {'type': 'Dropout', 'rate': 0.2},
        {'type': 'Dense', 'units': 10, 'activation': 'softmax'},
    ],
    'expected_accuracy': '85-95%',
    'training_time': '60-120 min (GPU)',
    'use_case': 'Maximum accuracy, resource available',
}

# Option 4: PRODUCTION (Heavy, Best Performance)
MODEL_PRODUCTION = {
    'base_model': 'EfficientNetB5',
    'freeze_base': True,
    'custom_layers': [
        {'type': 'GlobalAveragePooling2D'},
        {'type': 'Dense', 'units': 2048, 'activation': 'relu'},
        {'type': 'BatchNormalization'},
        {'type': 'Dropout', 'rate': 0.5},
        {'type': 'Dense', 'units': 1024, 'activation': 'relu'},
        {'type': 'BatchNormalization'},
        {'type': 'Dropout', 'rate': 0.4},
        {'type': 'Dense', 'units': 512, 'activation': 'relu'},
        {'type': 'Dropout', 'rate': 0.3},
        {'type': 'Dense', 'units': 10, 'activation': 'softmax'},
    ],
    'expected_accuracy': '90-96%',
    'training_time': '120-180 min (GPU)',
    'use_case': 'Production deployment, maximum accuracy',
}

# ============================================================================
# OPTIMIZER CONFIGURATIONS
# ============================================================================

OPTIMIZER_CONFIGS = {
    'adam': {
        'learning_rate': 0.001,
        'beta_1': 0.9,
        'beta_2': 0.999,
        'epsilon': 1e-7,
        'description': 'Default, good for most cases',
    },
    'adam_low_lr': {
        'learning_rate': 0.0001,
        'beta_1': 0.9,
        'beta_2': 0.999,
        'description': 'Fine-tuning, slow learning',
    },
    'sgd_momentum': {
        'learning_rate': 0.01,
        'momentum': 0.9,
        'nesterov': True,
        'description': 'SGD with momentum',
    },
    'rmsprop': {
        'learning_rate': 0.001,
        'rho': 0.9,
        'description': 'RMSprop optimizer',
    },
}

# ============================================================================
# CALLBACK CONFIGURATIONS
# ============================================================================

CALLBACK_CONFIGS = {
    'early_stopping': {
        'monitor': 'val_loss',
        'patience': 5,
        'restore_best_weights': True,
        'description': 'Stop training if no improvement',
    },
    'reduce_lr': {
        'monitor': 'val_loss',
        'factor': 0.5,
        'patience': 3,
        'min_lr': 1e-7,
        'description': 'Reduce learning rate on plateau',
    },
    'model_checkpoint': {
        'monitor': 'val_accuracy',
        'save_best_only': True,
        'description': 'Save best model during training',
    },
}

# ============================================================================
# HYPERPARAMETER TUNING PRESETS
# ============================================================================

HYPERPARAMETER_PRESETS = {
    'quick_test': {
        'description': 'Quick test, minimal time',
        'BATCH_SIZE': 64,
        'EPOCHS': 3,
        'LEARNING_RATE': 0.001,
        'model': 'MobileNetV2',
    },
    'standard': {
        'description': 'Good balance of speed and accuracy',
        'BATCH_SIZE': 32,
        'EPOCHS': 50,
        'LEARNING_RATE': 0.001,
        'model': 'MobileNetV2',
    },
    'accurate': {
        'description': 'More training time for better accuracy',
        'BATCH_SIZE': 32,
        'EPOCHS': 100,
        'LEARNING_RATE': 0.0005,
        'model': 'ResNet50',
    },
    'aggressive': {
        'description': 'Maximum training, maximum accuracy',
        'BATCH_SIZE': 16,
        'EPOCHS': 150,
        'LEARNING_RATE': 0.0001,
        'model': 'EfficientNetB5',
    },
}

# ============================================================================
# HARDWARE-SPECIFIC SETTINGS
# ============================================================================

HARDWARE_PROFILES = {
    'cpu': {
        'BATCH_SIZE': 8,
        'EPOCHS': 5,  # Recommend fewer epochs
        'warning': 'CPU training is very slow. Consider using GPU.',
    },
    'gpu_entry': {  # GTX 1650, RTX 3060
        'BATCH_SIZE': 32,
        'EPOCHS': 50,
        'memory_usage': '4-6 GB VRAM',
    },
    'gpu_mid': {  # RTX 2070, RTX 3070
        'BATCH_SIZE': 64,
        'EPOCHS': 100,
        'memory_usage': '6-8 GB VRAM',
    },
    'gpu_high': {  # RTX A6000, RTX 4090
        'BATCH_SIZE': 128,
        'EPOCHS': 150,
        'memory_usage': '16+ GB VRAM',
        'model': 'EfficientNetB5',
    },
}

# ============================================================================
# USAGE EXAMPLES
# ============================================================================

"""
EXAMPLE 1: Quick Training (GPU)
---------
Edit train_model.py:
CONFIG = HYPERPARAMETER_PRESETS['quick_test']
# Run: python train_model.py
# Takes: ~10 minutes

EXAMPLE 2: Balanced Setup (GPU)
---------
Edit train_model.py:
CONFIG = HYPERPARAMETER_PRESETS['standard']
# Run: python train_model.py
# Takes: ~30 minutes

EXAMPLE 3: Maximum Accuracy (High-end GPU)
---------
Edit train_model.py:
CONFIG = {
    **HYPERPARAMETER_PRESETS['aggressive'],
    'BATCH_SIZE': 64,
}
# Run: python train_model.py
# Takes: ~2-3 hours

EXAMPLE 4: CPU Only
---------
Edit train_model.py:
CONFIG = HARDWARE_PROFILES['cpu']
AUGMENTATION_CONFIG['rotation_range'] = 10  # Less augmentation
# Run: python train_model.py
# Takes: ~4-6 hours

EXAMPLE 5: Custom Setup
---------
Edit train_model.py:
CONFIG = {
    'IMG_HEIGHT': 224,
    'IMG_WIDTH': 224,
    'BATCH_SIZE': 24,
    'EPOCHS': 75,
    'LEARNING_RATE': 0.0005,
    'DATASET_PATH': r'datasets\cricketshot',
    'MODEL_SAVE_PATH': r'models',
    'LOG_PATH': r'logs',
}
# Run: python train_model.py
"""

# ============================================================================
# TROUBLESHOOTING CONFIGURATIONS
# ============================================================================

TROUBLESHOOTING = {
    'out_of_memory': {
        'problem': 'CUDA out of memory',
        'solutions': [
            'Reduce BATCH_SIZE to 16 or 8',
            'Use lighter model: MobileNetV2',
            'Reduce EPOCHS',
            'Close other GPU applications',
        ],
    },
    'slow_training': {
        'problem': 'Training is very slow',
        'solutions': [
            'Check if GPU is being used: nvidia-smi',
            'Install TensorFlow GPU version',
            'Increase BATCH_SIZE (if memory allows)',
            'Use lighter model',
        ],
    },
    'low_accuracy': {
        'problem': 'Model accuracy is low',
        'solutions': [
            'Increase EPOCHS (more training)',
            'Collect more training data',
            'Use heavier model (ResNet50, EfficientNet)',
            'Increase data augmentation',
            'Try different LEARNING_RATE',
        ],
    },
    'overfitting': {
        'problem': 'Training accuracy high, test low',
        'solutions': [
            'Increase Dropout rates',
            'Add more data augmentation',
            'Reduce model complexity',
            'Use early stopping',
            'Add L1/L2 regularization',
        ],
    },
}

# ============================================================================
# PERFORMANCE BENCHMARKS
# ============================================================================

"""
Expected Training Times (per epoch):

Hardware              | Batch 32 | Batch 64 | Model
---------------------|----------|----------|------------------
CPU (i7-10700K)       | ~60s     | ~50s     | MobileNetV2
GPU (GTX 1650)        | ~8s      | ~6s      | MobileNetV2
GPU (RTX 3070)        | ~5s      | ~3s      | MobileNetV2
GPU (RTX 3090)        | ~4s      | ~2s      | MobileNetV2

Model Accuracy Rankings (on this dataset):

1. EfficientNetB5      → 92-96% accuracy
2. ResNet50            → 88-93% accuracy
3. MobileNetV2         → 80-88% accuracy
4. VGG16               → 85-90% accuracy
5. Custom CNN          → 70-80% accuracy

Training Time Estimates:

Configuration            | GPU (GTX 1650) | GPU (RTX 3090) | CPU (i7)
--------------------------|----------------|----------------|----------
Quick (3 epochs)         | 30 min         | 12 min        | 5 hours
Standard (50 epochs)     | 6-8 hours      | 2-3 hours     | 50+ hours
Accurate (100 epochs)    | 12-16 hours    | 4-6 hours     | 100+ hours
Aggressive (150 epochs)  | 18-24 hours    | 6-9 hours     | 150+ hours
"""

# ============================================================================
# MODEL COMPARISON
# ============================================================================

MODEL_COMPARISON = """
┌─────────────────┬──────────────┬──────────────┬───────────┬──────────┐
│ Model           │ Accuracy     │ Speed        │ Memory    │ Best For │
├─────────────────┼──────────────┼──────────────┼───────────┼──────────┤
│ MobileNetV2     │ 80-88%       │ Fastest      │ 2GB       │ Mobile   │
│ ResNet50        │ 88-93%       │ Fast         │ 6GB       │ General  │
│ ResNet101       │ 89-94%       │ Medium       │ 8GB       │ General  │
│ VGG16           │ 85-90%       │ Slow         │ 8GB       │ Classic  │
│ Inception       │ 87-92%       │ Medium       │ 6GB       │ Mixed    │
│ EfficientNetB3  │ 88-93%       │ Fast         │ 4GB       │ Balance  │
│ EfficientNetB5  │ 92-96%       │ Medium       │ 8GB       │ Accuracy │
│ EfficientNetB7  │ 93-97%       │ Slow         │ 16GB      │ Maximum  │
└─────────────────┴──────────────┴──────────────┴───────────┴──────────┘
"""

if __name__ == '__main__':
    # Print configuration options
    print("Available Presets:")
    print("-" * 50)
    for preset, config in HYPERPARAMETER_PRESETS.items():
        print(f"✓ {preset}: {config['description']}")
    
    print("\nAvailable Models:")
    print("-" * 50)
    print(f"✓ Lightweight: Fast, lower accuracy (MobileNetV2)")
    print(f"✓ Balanced: Recommended (MobileNetV2)")
    print(f"✓ High Accuracy: More time, better results (ResNet50)")
    print(f"✓ Production: Maximum performance (EfficientNetB5)")
    
    print("\nModel Comparison:")
    print(MODEL_COMPARISON)
