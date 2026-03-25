import numpy as np
import cv2
from ultralytics import YOLOWorld

# 1. Setup Model
model = YOLOWorld('yolov8s-worldv2.pt')
model.set_classes(["water bottle", "bottle"])

# 2. Camera Constants (Replace these with your actual calibration data)
FOCAL_LENGTH = 200  # in pixels
BASELINE = 0.064378     # in meters (e.g., 6cm)

# 3. Load your disparity map (Assuming it's a saved .npy or grayscale image)
# If it's a grayscale image, ensure it's loaded as float32
disparity_map = cv2.imread('test_disparity.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)

# Run inference
results = model.predict('test_right.png', conf=0.1)

for result in results:
    boxes = result.boxes.xyxy.cpu().numpy()  # Get bounding boxes [x1, y1, x2, y2]
    clss = result.boxes.cls.cpu().numpy()    # Get class indices
    
    for box, cls in zip(boxes, clss):
        x1, y1, x2, y2 = map(int, box)
        label = model.names[int(cls)]
        
        # 4. Segment the disparity map using the bounding box
        roi_disparity = disparity_map[y1:y2, x1:x2]
        
        # 5. Filter out noise (0 or negative values)
        valid_pixels = roi_disparity[roi_disparity > 0]
        
        if valid_pixels.size > 0:
            # Use median to be robust against outliers/background bleed
            median_disparity = np.median(valid_pixels)
            
            # 6. Estimate Depth
            depth = (FOCAL_LENGTH * BASELINE) / median_disparity
            
            print(f"Object: {label} | Box: [{x1}, {y1}, {x2}, {y2}] | Depth: {depth:.2f} meters")
        else:
            print(f"Object: {label} detected, but no valid depth data found in box.")
