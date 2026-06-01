import os
import cv2
import glob

def extract_middle_frame(video_path, output_path):
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return False
        
    # Get total number of frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        print(f"Error: Video {video_path} has 0 frames.")
        cap.release()
        return False
        
    # Calculate the middle frame index
    middle_frame_index = total_frames // 2
    
    # Set the video position to the middle frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_index)
    
    # Read the frame
    ret, frame = cap.read()
    
    if not ret:
        print(f"Error: Could not read frame at index {middle_frame_index} for {video_path}")
        cap.release()
        return False
        
    # Save the frame
    cv2.imwrite(output_path, frame)
    cap.release()
    return True

def process_dataset(base_path):
    splits = ['train', 'val', 'test']
    total_extracted = 0
    
    for split in splits:
        split_path = os.path.join(base_path, split)
        if not os.path.exists(split_path):
            print(f"Warning: Path {split_path} does not exist. Skipping.")
            continue
            
        classes = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
        
        for cls in classes:
            class_path = os.path.join(split_path, cls)
            video_files = glob.glob(os.path.join(class_path, '*.avi'))
            
            for video_file in video_files:
                # Remove ._ prefix if it exists (macOS artifacts)
                basename = os.path.basename(video_file)
                if basename.startswith('._'):
                    continue
                    
                output_filename = os.path.splitext(video_file)[0] + '.jpg'
                
                if not os.path.exists(output_filename):
                    if extract_middle_frame(video_file, output_filename):
                        total_extracted += 1
                        if total_extracted % 100 == 0:
                            print(f"Extracted {total_extracted} frames so far...")
                
    print(f"Finished! Total frames extracted: {total_extracted}")

if __name__ == "__main__":
    dataset_path = r'datasets\cricketshot'
    print(f"Starting frame extraction for dataset at {dataset_path}...")
    process_dataset(dataset_path)
