from ultralytics import YOLOWorld

# Load the smallest model for performance
model = YOLOWorld('yolov8s-worldv2.pt')

# Define what you want to find (no retraining needed!)
model.set_classes(["banana", "scissors"])

# Run inference on a local image or camera stream
results = model.predict('test_image.jpeg', save=True, conf=0.1)
