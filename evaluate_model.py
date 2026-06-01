"""
Cricket Shot Classification - Model Evaluation
Evaluates the trained model on test set with detailed metrics and visualizations
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pathlib import Path
import json

# Configuration
CONFIG = {
    'IMG_HEIGHT': 224,
    'IMG_WIDTH': 224,
    'BATCH_SIZE': 32,
    'DATASET_PATH': r'datasets\cricketshot',
    'MODEL_PATH': r'models',
    'RESULTS_PATH': r'results',
}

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

CLASS_NAMES = list(CLASS_LABELS.keys())

class CricketShotEvaluator:
    def __init__(self, config):
        self.config = config
        os.makedirs(self.config['RESULTS_PATH'], exist_ok=True)
        
    def load_model(self, model_path=None):
        """Load trained model"""
        if model_path is None:
            # Find latest model
            model_files = list(Path(self.config['MODEL_PATH']).glob('*.h5'))
            if not model_files:
                raise FileNotFoundError("No model found in models directory")
            model_path = max(model_files, key=os.path.getctime)
        
        print(f"[INFO] Loading model from {model_path}")
        model = keras.models.load_model(model_path)
        return model
    
    def load_test_data(self):
        """Load test dataset"""
        print("[INFO] Loading test data...")
        
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_path = os.path.join(self.config['DATASET_PATH'], 'test')
        
        test_generator = test_datagen.flow_from_directory(
            test_path,
            target_size=(self.config['IMG_HEIGHT'], self.config['IMG_WIDTH']),
            batch_size=self.config['BATCH_SIZE'],
            class_mode='categorical',
            shuffle=False
        )
        
        print(f"[INFO] Test samples loaded: {len(test_generator.filenames)}")
        return test_generator
    
    def evaluate_model(self, model, test_gen):
        """Evaluate model on test set"""
        print("[INFO] Evaluating model...")
        
        # Get predictions
        predictions = model.predict(test_gen, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = test_gen.classes
        
        # Calculate metrics
        accuracy = accuracy_score(true_classes, predicted_classes)
        
        print(f"\n[RESULTS] Overall Test Accuracy: {accuracy:.4f}")
        
        return predicted_classes, true_classes, predictions
    
    def generate_reports(self, predicted_classes, true_classes):
        """Generate classification reports"""
        print("[INFO] Generating classification reports...")
        
        # Classification report
        report = classification_report(
            true_classes,
            predicted_classes,
            target_names=CLASS_NAMES,
            output_dict=True
        )
        
        # Print text report
        print("\n" + "="*80)
        print("CLASSIFICATION REPORT")
        print("="*80)
        print(classification_report(
            true_classes,
            predicted_classes,
            target_names=CLASS_NAMES
        ))
        
        # Save JSON report
        report_path = os.path.join(self.config['RESULTS_PATH'], 'classification_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"[INFO] Report saved to {report_path}")
        
        return report
    
    def plot_confusion_matrix(self, true_classes, predicted_classes):
        """Plot and save confusion matrix"""
        print("[INFO] Plotting confusion matrix...")
        
        cm = confusion_matrix(true_classes, predicted_classes)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix - Cricket Shot Classification', fontsize=16)
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('True', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save plot
        cm_path = os.path.join(self.config['RESULTS_PATH'], 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        print(f"[INFO] Confusion matrix saved to {cm_path}")
        plt.close()
    
    def plot_per_class_accuracy(self, report):
        """Plot per-class accuracy"""
        print("[INFO] Plotting per-class accuracy...")
        
        class_accuracies = []
        for class_name in CLASS_NAMES:
            recall = report[class_name]['recall']
            class_accuracies.append(recall)
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(CLASS_NAMES, class_accuracies, color='steelblue', edgecolor='black')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom')
        
        plt.title('Per-Class Recall (Sensitivity)', fontsize=14)
        plt.xlabel('Cricket Shot Type', fontsize=12)
        plt.ylabel('Recall', fontsize=12)
        plt.ylim(0, 1.1)
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        acc_path = os.path.join(self.config['RESULTS_PATH'], 'per_class_accuracy.png')
        plt.savefig(acc_path, dpi=300, bbox_inches='tight')
        print(f"[INFO] Per-class accuracy plot saved to {acc_path}")
        plt.close()
    
    def run(self, model_path=None):
        """Execute complete evaluation pipeline"""
        try:
            # Load model and data
            model = self.load_model(model_path)
            test_gen = self.load_test_data()
            
            # Evaluate
            pred_classes, true_classes, predictions = self.evaluate_model(model, test_gen)
            
            # Generate reports
            report = self.generate_reports(pred_classes, true_classes)
            
            # Create visualizations
            self.plot_confusion_matrix(true_classes, pred_classes)
            self.plot_per_class_accuracy(report)
            
            print(f"\n[SUCCESS] Evaluation complete! Results saved to {self.config['RESULTS_PATH']}")
            
        except Exception as e:
            print(f"[ERROR] Evaluation failed: {str(e)}")
            raise

if __name__ == "__main__":
    evaluator = CricketShotEvaluator(CONFIG)
    evaluator.run()
