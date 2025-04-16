import cv2

def capture_frame():
    # Corrected string: fixed 'appsink' and added drop=True for stability
    gst_str = (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM), width=1920, height=1080, format=NV12 ! "
        "nvvidconv ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! appsink drop=True"
    )

    # Use CAP_GSTREAMER explicitly
    cap = cv2.VideoCapture(gst_str, cv2.CAP_GSTREAMER)

    if cap.isOpened():
        # It's good practice to grab a few frames to let auto-exposure settle
        for _ in range(5):
            ret, frame = cap.read()
            
        if ret:
            cv2.imwrite("frame.jpg", frame)
            print("Frame saved successfully")
        else:
            print("Timed out or failed to read frame")
            
        cap.release()
    else:
        print("Could not open camera. Check if nvargus-daemon is running.")

if __name__ == "__main__":
    capture_frame()
