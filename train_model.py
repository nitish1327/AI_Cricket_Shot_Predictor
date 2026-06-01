"""
Cricket Shot Classification - Model Training
Trains a transfer learning model (MobileNetV2) on cricket shot dataset
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from sklearn.utils import class_weight
import matplotlib.pyplot as plt
from datetime import datetime

# Configuration
CONFIG = {
    'IMG_HEIGHT': 224,
    'IMG_WIDTH': 224,
    'BATCH_SIZE': 32,
    'EPOCHS': 50,
    'LEARNING_RATE': 0.001,
    'DATASET_PATH': r'datasets\cricketshot',
    'MODEL_SAVE_PATH': r'models',
    'LOG_PATH': r'logs',
}

# Class labels
CLASS_LABELS = {
    'cover': 0,
    'defense': 1,
    'flick': 2,
    'hook': 3,
    'late_cut': 4,
    'lofted': 5,
    'pull': 6,
    'square_cut': 7,
    'straight': 8,
    'sweep': 9
}

class CricketShotTrainer:
    def __init__(self, config):
        self.config = config
        self.setup_directories()
        self.history = None
        
    def setup_directories(self):
        """Create necessary directories"""
        os.makedirs(self.config['MODEL_SAVE_PATH'], exist_ok=True)
        os.makedirs(self.config['LOG_PATH'], exist_ok=True)
        
    def load_and_preprocess_data(self):
        """Load data using ImageDataGenerator"""
        print("[INFO] Loading and preprocessing data...")
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            fill_mode='nearest'
        )
        
        # Only rescaling for validation and test
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Load training data
        train_path = os.path.join(self.config['DATASET_PATH'], 'train')
        train_generator = train_datagen.flow_from_directory(
            train_path,
            target_size=(self.config['IMG_HEIGHT'], self.config['IMG_WIDTH']),
            batch_size=self.config['BATCH_SIZE'],
            class_mode='categorical',
            shuffle=True
        )
        
        # Load validation data
        val_path = os.path.join(self.config['DATASET_PATH'], 'val')
        val_generator = val_test_datagen.flow_from_directory(
            val_path,
            target_size=(self.config['IMG_HEIGHT'], self.config['IMG_WIDTH']),
            batch_size=self.config['BATCH_SIZE'],
            class_mode='categorical',
            shuffle=False
        )
        
        # Load test data
        test_path = os.path.join(self.config['DATASET_PATH'], 'test')
        test_generator = val_test_datagen.flow_from_directory(
            test_path,
            target_size=(self.config['IMG_HEIGHT'], self.config['IMG_WIDTH']),
            batch_size=self.config['BATCH_SIZE'],
            class_mode='categorical',
            shuffle=False
        )
        
        print("[INFO] Data loaded successfully!")
        print(f"  Training samples: {len(train_generator.filenames)}")
        print(f"  Validation samples: {len(val_generator.filenames)}")
        print(f"  Test samples: {len(test_generator.filenames)}")
        
        return train_generator, val_generator, test_generator
    
    def build_model(self):
        """Build transfer learning model using MobileNetV2"""
        print("[INFO] Building Transfer Learning Model (MobileNetV2)...")
        
        # Load pre-trained MobileNetV2
        base_model = MobileNetV2(
            input_shape=(self.config['IMG_HEIGHT'], self.config['IMG_WIDTH'], 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model weights
        base_model.trainable = False
        
        # Build custom top layers
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(10, activation='softmax')  # 10 cricket shot classes
        ])
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=self.config['LEARNING_RATE'])
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("[INFO] Model built successfully!")
        model.summary()
        return model
    
    def train(self, model, train_gen, val_gen):
        """Train the model"""
        print("[INFO] Starting training...")
        
        # Callbacks
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_path = os.path.join(
            self.config['MODEL_SAVE_PATH'],
            f'best_model_{timestamp}.h5'
        )
        
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                verbose=1,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        self.history = model.fit(
            train_gen,
            epochs=self.config['EPOCHS'],
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        print("[INFO] Training completed!")
        return checkpoint_path
    
    def plot_training_history(self):
        """Plot training history"""
        print("[INFO] Plotting training history...")
        
        if self.history is None:
            print("[WARNING] No training history found!")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy plot
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Loss plot
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_path = os.path.join(self.config['LOG_PATH'], f'training_history_{timestamp}.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"[INFO] Training history saved to {plot_path}")
        plt.close()
    
    def run(self):
        """Execute complete training pipeline"""
        try:
            # Load data
            train_gen, val_gen, test_gen = self.load_and_preprocess_data()
            
            # Build model
            model = self.build_model()
            
            # Train model
            best_model_path = self.train(model, train_gen, val_gen)
            
            # Plot history
            self.plot_training_history()
            
            # Evaluate on test set
            print("\n[INFO] Evaluating on test set...")
            test_loss, test_accuracy = model.evaluate(test_gen)
            print(f"Test Loss: {test_loss:.4f}")
            print(f"Test Accuracy: {test_accuracy:.4f}")
            
            # Save final model
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            final_model_path = os.path.join(
                self.config['MODEL_SAVE_PATH'],
                f'cricket_shot_model_{timestamp}.h5'
            )
            model.save(final_model_path)
            print(f"\n[SUCCESS] Model saved to {final_model_path}")
            
            return model, best_model_path, final_model_path
            
        except Exception as e:
            print(f"[ERROR] Training failed: {str(e)}")
            raise

if __name__ == "__main__":
    # Create trainer and run
    trainer = CricketShotTrainer(CONFIG)
    model, best_path, final_path = trainer.run()
    
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Best model checkpoint: {best_path}")
    print(f"Final model: {final_path}")
    print("="*60)
