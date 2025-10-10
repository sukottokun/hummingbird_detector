#!/usr/bin/env python3
"""
Enhanced bird detector with basic unique bird tracking using color histograms
"""

import cv2
import numpy as np
import datetime
import os
import time
from collections import defaultdict

# Camera settings
CAMERA_WIDTH = 1640
CAMERA_HEIGHT = 1232
FPS = 30

# Detection zone
BIRD_AREA = (400, 300, 600, 400)

# Bird size filter
MIN_BIRD_SIZE = 200
MAX_BIRD_SIZE = 5000

# Tracking settings
COLOR_SIMILARITY_THRESHOLD = 0.75  # How similar colors need to be (0-1)
TIME_BEFORE_NEW_BIRD = 30  # Seconds before considering same colors as "new" bird

# Create folder for detections
DETECT_FOLDER = "bird_detections"
if not os.path.exists(DETECT_FOLDER):
    os.makedirs(DETECT_FOLDER)

class BirdTracker:
    """Track unique birds using color histogram matching"""
    
    def __init__(self):
        self.known_birds = []  # List of {id, color_hist, last_seen, image_count}
        self.next_bird_id = 1
        
    def extract_color_histogram(self, bird_image):
        """Extract color histogram from bird region"""
        # Convert to HSV (better for color matching than RGB)
        hsv = cv2.cvtColor(bird_image, cv2.COLOR_BGR2HSV)
        
        # Calculate histogram for Hue and Saturation channels
        hist_h = cv2.calcHist([hsv], [0], None, [30], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256])
        
        # Normalize
        hist_h = cv2.normalize(hist_h, hist_h).flatten()
        hist_s = cv2.normalize(hist_s, hist_s).flatten()
        
        # Combine histograms
        combined_hist = np.concatenate([hist_h, hist_s])
        return combined_hist
    
    def compare_histograms(self, hist1, hist2):
        """Compare two histograms, return similarity (0-1, 1=identical)"""
        return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    
    def identify_bird(self, bird_image, current_time):
        """
        Identify if this is a known bird or a new one.
        Returns: (bird_id, is_new_bird)
        """
        bird_hist = self.extract_color_histogram(bird_image)
        
        # Remove old sightings (birds not seen in a while)
        self.known_birds = [
            b for b in self.known_birds 
            if (current_time - b['last_seen']) < TIME_BEFORE_NEW_BIRD
        ]
        
        # Try to match with known birds
        best_match_id = None
        best_similarity = 0
        
        for known_bird in self.known_birds:
            similarity = self.compare_histograms(bird_hist, known_bird['color_hist'])
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match_id = known_bird['id']
        
        # Is it a match?
        if best_similarity >= COLOR_SIMILARITY_THRESHOLD:
            # Update last seen time
            for bird in self.known_birds:
                if bird['id'] == best_match_id:
                    bird['last_seen'] = current_time
                    bird['image_count'] += 1
                    break
            return best_match_id, False
        else:
            # New bird!
            new_bird = {
                'id': self.next_bird_id,
                'color_hist': bird_hist,
                'last_seen': current_time,
                'image_count': 1
            }
            self.known_birds.append(new_bird)
            bird_id = self.next_bird_id
            self.next_bird_id += 1
            return bird_id, True

def setup_camera():
    """Set up the IMX219 camera"""
    camera_pipeline = (
        f"nvarguscamerasrc sensor-id=0 ! "
        f"video/x-raw(memory:NVMM), width={CAMERA_WIDTH}, height={CAMERA_HEIGHT}, "
        f"format=NV12, framerate={FPS}/1 ! "
        f"nvvidconv ! video/x-raw, format=BGRx ! "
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
    Returns: (bird_regions, annotated_frame)
    bird_regions is a list of cropped bird images
    """
    x, y, w, h = BIRD_AREA
    bird_area = frame[y:y+h, x:x+w]
    
    # Find what's moving
    motion_mask = bg_subtractor.apply(bird_area)
    
    # Clean up noise
    kernel = np.ones((3,3), np.uint8)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)
    
    # Find all the moving blobs
    contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, 
                                    cv2.CHAIN_APPROX_SIMPLE)
    
    bird_regions = []
    
    # Check each blob
    for contour in contours:
        size = cv2.contourArea(contour)
        
        if MIN_BIRD_SIZE <= size <= MAX_BIRD_SIZE:
            bx, by, bw, bh = cv2.boundingRect(contour)
            
            # Check shape ratio
            if bh > 0:
                shape_ratio = bw / bh
                if 0.3 <= shape_ratio <= 3.0:
                    # Extract bird image with some padding
                    padding = 10
                    crop_x = max(0, bx - padding)
                    crop_y = max(0, by - padding)
                    crop_w = min(w - crop_x, bw + 2*padding)
                    crop_h = min(h - crop_y, bh + 2*padding)
                    
                    bird_img = bird_area[crop_y:crop_y+crop_h, crop_x:crop_x+crop_w]
                    
                    if bird_img.size > 0:  # Make sure we got something
                        bird_regions.append({
                            'image': bird_img,
                            'bbox': (x + bx, y + by, bw, bh),
                            'size': size
                        })
    
    # Draw the detection zone
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.putText(frame, "Detection Zone", (x, y - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    return bird_regions, frame

def main():
    camera = setup_camera()
    if camera is None:
        return
    
    bg_subtractor = cv2.createBackgroundSubtractorMOG2()
    tracker = BirdTracker()
    
    print("\n" + "="*50)
    print("UNIQUE BIRD TRACKER")
    print("="*50)
    print("Tracking individual birds by color signature...")
    print("Press Ctrl+C to stop")
    print("="*50 + "\n")
    
    detection_count = 0
    frame_count = 0
    last_save_time = 0
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                print("❌ Lost camera connection")
                break
            
            frame_count += 1
            current_time = time.time()
            
            # Look for birds
            bird_regions, annotated_frame = detect_birds(frame, bg_subtractor)
            
            # Process each detected bird
            for bird_data in bird_regions:
                bird_img = bird_data['image']
                bbox = bird_data['bbox']
                size = bird_data['size']
                
                # Identify the bird
                bird_id, is_new = tracker.identify_bird(bird_img, current_time)
                
                # Draw bounding box
                bx, by, bw, bh = bbox
                color = (0, 255, 0) if is_new else (255, 165, 0)  # Green=new, Orange=known
                cv2.rectangle(annotated_frame, (bx, by), (bx + bw, by + bh), color, 2)
                
                label = f"Bird #{bird_id} {'(NEW!)' if is_new else ''} ({int(size)}px)"
                cv2.putText(annotated_frame, label, (bx, by - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Save image (throttled)
                if (current_time - last_save_time) > 1:
                    detection_count += 1
                    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"bird{bird_id}_{detection_count}_{timestamp}.jpg"
                    filepath = os.path.join(DETECT_FOLDER, filename)
                    
                    cv2.imwrite(filepath, annotated_frame)
                    
                    if is_new:
                        print(f"🐦 NEW BIRD #{bird_id}! Saved: {filename}")
                    else:
                        print(f"🔄 Bird #{bird_id} returned! Saved: {filename}")
                    
                    last_save_time = current_time
            
            # Print status
            if frame_count % 100 == 0:
                unique_count = len([b for b in tracker.known_birds])
                print(f"📊 Frames: {frame_count} | Unique birds: {unique_count} | Total detections: {detection_count}")
            
            time.sleep(0.03)
    
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping...")
    
    finally:
        camera.release()
        
        # Print summary
        print("\n" + "="*50)
        print("TRACKING SUMMARY")
        print("="*50)
        for bird in tracker.known_birds:
            print(f"Bird #{bird['id']}: {bird['image_count']} images captured")
        print(f"\nTotal unique birds tracked: {tracker.next_bird_id - 1}")
        print(f"Check the '{DETECT_FOLDER}' folder for saved images")
        print("="*50)

if __name__ == "__main__":
    main()

