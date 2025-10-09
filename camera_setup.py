#!/usr/bin/env python3
"""
- Connects to the Arducam IMX219 to Jetson Orin Nano
- Capture video frames
- Save test images to verify it's working
"""

import cv2
import datetime
import os

# Camera settings for IMX219
CAMERA_WIDTH = 1640
CAMERA_HEIGHT = 1232
FPS = 30

# Create a folder for our test images
TEST_FOLDER = "camera_test"
if not os.path.exists(TEST_FOLDER):
    os.makedirs(TEST_FOLDER)

def setup_camera():
    """
    This creates the special GStreamer pipeline for the IMX219 camera.
    GStreamer is what Jetson uses to talk to the camera hardware.
    """

    # This is the "magic string" that makes the IMX219 work on Jetson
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
        print("❌ Camera failed to open! Check your connections.")
        return None

    print("✅ Camera is working!")
    return camera

def main():
    # Start the camera
    camera = setup_camera()
    if camera is None:
        return

    print("\n" + "="*50)
    print("LESSON 1: CAMERA TEST")
    print("="*50)
    print("The camera will capture 10 frames and save them.")
    print("Check the 'camera_test' folder to see your images!")
    print("="*50 + "\n")

    # Capture 10 test frames
    for i in range(10):
        ret, frame = camera.read()

        if not ret:
            print(f"❌ Failed to capture frame {i+1}")
            continue

        # Save the frame as an image
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"test_frame_{i+1}_{timestamp}.jpg"
        filepath = os.path.join(TEST_FOLDER, filename)

        cv2.imwrite(filepath, frame)
        print(f"✅ Saved: {filename} ({frame.shape[1]}x{frame.shape[0]} pixels)")

    # Clean up
    camera.release()

    print("\n" + "="*50)
    print("✨ SUCCESS! Check your images in the 'camera_test' folder")
    print("Next step: Lesson 2 - Motion Detection")
    print("="*50)

if __name__ == "__main__":
    main()
