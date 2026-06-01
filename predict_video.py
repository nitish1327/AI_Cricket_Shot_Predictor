import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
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

def load_latest_model():
    """Load the latest trained model from the models directory."""
    model_files = list(Path(CONFIG['MODEL_PATH']).glob('*.h5'))
    if not model_files:
        raise FileNotFoundError(f"No model found in {CONFIG['MODEL_PATH']}")
    model_path = max(model_files, key=os.path.getctime)
    print(f"[INFO] Loading model from {model_path}")
    return keras.models.load_model(model_path)

def preprocess_frame(frame):
    """Resize and normalize an OpenCV frame for the model."""
    # Convert BGR to RGB
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Resize
    img = cv2.resize(img, (CONFIG['IMG_WIDTH'], CONFIG['IMG_HEIGHT']))
    # Convert to array and normalize
    img_array = np.array(img) / 255.0
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def get_video_prediction(video_path, model, sample_count=10):
    """Samples frames from the video, predicts on them, and averages the results."""
    print(f"[INFO] Analyzing video to calculate average prediction...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        raise ValueError(f"Video {video_path} has 0 frames.")
        
    # Determine which frames to sample
    step = max(1, total_frames // sample_count)
    frame_indices = list(range(0, total_frames, step))[:sample_count]
    
    all_predictions = []
    
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            processed = preprocess_frame(frame)
            pred = model.predict(processed, verbose=0)
            all_predictions.append(pred[0])
            
    cap.release()
    
    if not all_predictions:
        raise ValueError("Could not read any frames for prediction.")
        
    # Average the probabilities across sampled frames
    avg_probabilities = np.mean(all_predictions, axis=0)
    top_class_idx = np.argmax(avg_probabilities)
    confidence = avg_probabilities[top_class_idx]
    
    return CLASS_NAMES[top_class_idx], confidence

def create_annotated_video(input_path, output_path, predicted_class, confidence):
    """Reads the video, draws the prediction on every frame, and saves it."""
    print(f"[INFO] Generating annotated video: {output_path}")
    cap = cv2.VideoCapture(input_path)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Define the codec and create VideoWriter object (XVID for .avi output)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    text = f"Shot: {predicted_class.upper()} ({confidence*100:.1f}%)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    
    # Get text size for background rectangle
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = 20, 40
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Draw semi-transparent black rectangle background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 10, y - text_height - 10), (x + text_width + 10, y + baseline + 10), (0, 0, 0), -1)
        # Apply the overlay
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw white text
        cv2.putText(frame, text, (x, y), font, font_scale, (255, 255, 255), thickness)
        
        out.write(frame)
        frame_count += 1
        
    cap.release()
    out.release()
    print(f"[SUCCESS] Saved annotated video with {frame_count} frames to {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Predict cricket shot from video and generate annotated output.')
    parser.add_argument('--video', type=str, required=True, help='Path to input video file')
    parser.add_argument('--output', type=str, default='output_prediction.avi', help='Path to save annotated video')
    
    args = parser.parse_args()
    
    try:
        model = load_latest_model()
        predicted_class, confidence = get_video_prediction(args.video, model)
        print(f"[RESULT] Overall Prediction: {predicted_class} with {confidence*100:.2f}% confidence.")
        
        create_annotated_video(args.video, args.output, predicted_class, confidence)
        
    except Exception as e:
        print(f"[ERROR] Video prediction failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
