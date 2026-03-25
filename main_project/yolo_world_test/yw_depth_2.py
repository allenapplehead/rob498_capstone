import numpy as np
import cv2
from ultralytics import YOLOWorld

# 1. Setup Model
model = YOLOWorld('yolov8s-worldv2.pt')
model.set_classes(["hand"])

# 2. Camera Constants
FOCAL_LENGTH = 1144  
BASELINE = 0.064378    

# 3. Load Images
image_path = 'test_left.png'
test_img = cv2.imread(image_path)
disparity_raw = cv2.imread('test_disparity.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)

# Create a copy of the disparity map for visualization (normalized to 0-255)
disp_vis = cv2.normalize(disparity_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
disp_vis = cv2.cvtColor(disp_vis, cv2.COLOR_GRAY2BGR)

# Run inference
results = model.predict(image_path, conf=0.005)

for result in results:
    boxes = result.boxes.xyxy.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy()

    for box, cls in zip(boxes, clss):
        x1, y1, x2, y2 = map(int, box)
        label = model.names[int(cls)]

        # 4. Segment and Calculate Depth
        roi_disparity = disparity_raw[y1:y2, x1:x2]
        valid_pixels = roi_disparity[roi_disparity > 0]

        if valid_pixels.size > 0:
            median_disparity = np.median(valid_pixels)
            depth = (FOCAL_LENGTH * BASELINE) / median_disparity
            depth_text = f"{depth:.2f}m"
        else:
            depth_text = "N/A"

        # --- DRAWING ON IMAGES ---
        for img in [test_img, disp_vis]:
            # Draw Bounding Box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # Draw Label + Depth
            display_str = f"{label}: {depth_text}"
            cv2.putText(img, display_str, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        print(f"Object: {label} | Depth: {depth_text}")

# 5. Save the output images
cv2.imwrite('output_test_right.png', test_img)
cv2.imwrite('output_disparity.png', disp_vis)

print("Images saved: output_test_right.png and output_disparity.png")
