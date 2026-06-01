"""
Cricket Shot Classification - Prediction
Make predictions on new images using the trained model
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# Configuration
CONFIG = {
    'IMG_HEIGHT': 224,
    'IMG_WIDTH': 224,
    'MODEL_PATH': r'models',
}

CLASS_NAMES = ['cover', 'defense', 'flick', 'hook', 'late_cut', 
               'lofted', 'pull', 'square_cut', 'straight', 'sweep']

class CricketShotPredictor:
    def __init__(self, model_path=None):
        self.model = self.load_model(model_path)
        
    def load_model(self, model_path=None):
        """Load trained model"""
        if model_path is None:
            # Find latest model
            model_files = list(Path(CONFIG['MODEL_PATH']).glob('*.h5'))
            if not model_files:
                raise FileNotFoundError(f"No model found in {CONFIG['MODEL_PATH']}")
            model_path = max(model_files, key=os.path.getctime)
        
        print(f"[INFO] Loading model from {model_path}")
        model = keras.models.load_model(model_path)
        return model
    
    def preprocess_image(self, image_path):
        """Load and preprocess image"""
        # Open image
        img = Image.open(image_path).convert('RGB')
        
        # Resize
        img = img.resize((CONFIG['IMG_WIDTH'], CONFIG['IMG_HEIGHT']))
        
        # Convert to array
        img_array = np.array(img) / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array, Image.open(image_path)
    
    def predict(self, image_path, top_k=3):
        """Make prediction on image"""
        print(f"[INFO] Processing image: {image_path}")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Preprocess image
        img_array, original_img = self.preprocess_image(image_path)
        
        # Get predictions
        predictions = self.model.predict(img_array, verbose=0)
        
        # Get top-k predictions
        top_indices = np.argsort(predictions[0])[::-1][:top_k]
        
        print("\n" + "="*60)
        print("PREDICTIONS")
        print("="*60)
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Size: {original_img.size}")
        print("-"*60)
        
        results = {}
        for i, idx in enumerate(top_indices, 1):
            class_name = CLASS_NAMES[idx]
            confidence = predictions[0][idx]
            results[class_name] = float(confidence)
            print(f"{i}. {class_name:15} - {confidence:.4f} ({confidence*100:.2f}%)")
        
        print("="*60)
        
        return results, original_img
    
    def predict_and_visualize(self, image_path, save_path=None):
        """Make prediction and visualize results"""
        results, original_img = self.predict(image_path)
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Original image
        axes[0].imshow(original_img)
        axes[0].set_title('Input Image', fontsize=12)
        axes[0].axis('off')
        
        # Prediction bar chart
        class_names = list(results.keys())
        confidences = list(results.values())
        
        bars = axes[1].barh(class_names, confidences, color='steelblue', edgecolor='black')
        
        # Add percentage labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            axes[1].text(width, bar.get_y() + bar.get_height()/2.,
                        f' {width:.2%}',
                        ha='left', va='center')
        
        axes[1].set_xlabel('Confidence', fontsize=12)
        axes[1].set_title('Predictions', fontsize=12)
        axes[1].set_xlim(0, 1)
        axes[1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"[INFO] Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return results

def main():
    parser = argparse.ArgumentParser(description='Predict cricket shot from image')
    parser.add_argument('--image', type=str, required=True, help='Path to image file')
    parser.add_argument('--model', type=str, default=None, help='Path to model file')
    parser.add_argument('--save', type=str, default=None, help='Path to save visualization')
    parser.add_argument('--top-k', type=int, default=3, help='Number of top predictions')
    
    args = parser.parse_args()
    
    try:
        # Create predictor
        predictor = CricketShotPredictor(args.model)
        
        # If save path provided, visualize
        if args.save:
            os.makedirs(os.path.dirname(args.save) if os.path.dirname(args.save) else '.', exist_ok=True)
            predictor.predict_and_visualize(args.image, args.save)
        else:
            predictor.predict(args.image, top_k=args.top_k)
        
    except Exception as e:
        print(f"[ERROR] Prediction failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
