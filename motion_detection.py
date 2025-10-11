#!/usr/bin/env python3
"""
- Uses background subtraction to find moving objects
- Filters out noise and find bird-sized objects
- Draws boxes around detected birds
- Save images when birds are detected
kill pkill -f motion_detection.py
start python3 motion_detection.py > detector_log.txt 2>&1
"""

import cv2
import numpy as np
import datetime
import os
import time

# Camera settings
CAMERA_WIDTH = 1640
CAMERA_HEIGHT = 1232
FPS = 30

# Detection zone - where to look for birds (x, y, width, height)
# Adjust these numbers to focus on your bird feeder!
BIRD_AREA = (800, 100, 600, 450)

# Bird size filter (in pixels) - TUNED to reduce false positives
MIN_BIRD_SIZE = 1200     # Increased to filter out leaves/small motion
MAX_BIRD_SIZE = 8000    # Maximum reasonable bird size

# Advanced filters to reduce false positives
MIN_MOTION_INTENSITY = 50    # Ignore subtle movements
MIN_MOTION_PERCENT = 40      # % of bounding box that must be actual motion

# Create folder for detections
DETECT_FOLDER = "bird_detections"
if not os.path.exists(DETECT_FOLDER):
    os.makedirs(DETECT_FOLDER)

def setup_camera():
    """Set up the IMX219 camera"""
    camera_pipeline = (
        f"nvarguscamerasrc sensor-id=0 ! "
        f"video/x-raw(memory:NVMM), width={CAMERA_WIDTH}, height={CAMERA_HEIGHT}, "
        f"format=NV12, framerate={FPS}/1 ! "
        f"nvvidconv flip-method=2 ! video/x-raw, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! appsink"
    )
    
    print("🎥 Starting camera...")
    camera = cv2.VideoCapture(camera_pipeline, cv2.CAP_GSTREAMER)
    
    if not camera.isOpened():
        print("❌ Camera failed to open!")
        return None
    
    print("✅ Camera ready!")
    return camera

def detect_birds(frame, bg_subtractor):
    """
    Look for bird-sized moving objects in the frame.
    Returns: (found_bird, annotated_frame)
    """
    
    # Extract just the bird watching area
    x, y, w, h = BIRD_AREA
    bird_area = frame[y:y+h, x:x+w]
    
    # Find what's moving using background subtraction
    # This compares current frame to recent frames and finds differences
    motion_mask = bg_subtractor.apply(bird_area, learningRate=0.001)
    
    # Apply intensity threshold to ignore slight movements (wind, shadows)
    _, motion_mask = cv2.threshold(motion_mask, MIN_MOTION_INTENSITY, 255, cv2.THRESH_BINARY)
    
    # Aggressive noise cleanup to filter out leaves and small motion
    kernel = np.ones((5,5), np.uint8)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Find all the moving blobs
    contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, 
                                    cv2.CHAIN_APPROX_SIMPLE)
    
    found_bird = False
    
    # Check each blob to see if it's bird-sized
    for contour in contours:
        size = cv2.contourArea(contour)
        
        # Is it the right size for a bird?
        if MIN_BIRD_SIZE <= size <= MAX_BIRD_SIZE:
            # Get bounding box
            bx, by, bw, bh = cv2.boundingRect(contour)
            
            # Check shape ratio (birds aren't super long and skinny)
            if bh > 0:
                shape_ratio = bw / bh
                if 0.3 <= shape_ratio <= 3.0:
                    # Additional filters to reduce false positives
                    bbox_area = bw * bh
                    motion_percent = (size / bbox_area * 100) if bbox_area > 0 else 0
                    
                    # Check solidity (how "filled in" the shape is)
                    hull = cv2.convexHull(contour)
                    hull_area = cv2.contourArea(hull)
                    solidity = (size / hull_area) if hull_area > 0 else 0
                    
                    # Only count as bird if motion is dense enough and shape is solid
                    if motion_percent >= MIN_MOTION_PERCENT and solidity >= 0.5:
                        found_bird = True
                        
                        # Draw green box around the bird
                        cv2.rectangle(frame, (x + bx, y + by), 
                                    (x + bx + bw, y + by + bh), (0, 255, 0), 2)
                        cv2.putText(frame, f"BIRD! ({int(size)}px)", 
                                  (x + bx, y + by - 10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Draw the detection zone boundary
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.putText(frame, "Detection Zone", (x, y - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    return found_bird, frame

def main():
    camera = setup_camera()
    if camera is None:
        return
    
    # Create the background subtractor
    # This learns what the "normal" background looks like
    bg_subtractor = cv2.createBackgroundSubtractorMOG2()
    
    print("\n" + "="*50)
    print("LESSON 2: MOTION DETECTION")
    print("="*50)
    print("Watching for birds...")
    print("Images will be saved when birds are detected!")
    print("Press Ctrl+C to stop")
    print("="*50 + "\n")
    
    bird_count = 0
    frame_count = 0
    last_save_time = 0
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                print("❌ Lost camera connection")
                break
            
            frame_count += 1
            
            # Look for birds!
            bird_detected, annotated_frame = detect_birds(frame, bg_subtractor)
            
            # If we found a bird, save the image (but not too often)
            current_time = time.time()
            if bird_detected and (current_time - last_save_time) > 2:
                bird_count += 1
                timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"bird_{bird_count}_{timestamp}.jpg"
                filepath = os.path.join(DETECT_FOLDER, filename)
                
                cv2.imwrite(filepath, annotated_frame)
                print(f"🐦 Bird #{bird_count} detected! Saved: {filename}")
                last_save_time = current_time
            
            # Print status every 100 frames
            if frame_count % 100 == 0:
                print(f"📊 Processed {frame_count} frames, found {bird_count} birds")
            
            # Small delay to not overload the system
            time.sleep(0.03)
    
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping...")
    
    finally:
        camera.release()
        print(f"\n✨ Done! Found {bird_count} birds total")
        print(f"Check the '{DETECT_FOLDER}' folder for saved images")
        print("\nNext step: Lesson 3 - Video Recording")

if __name__ == "__main__":
    main()