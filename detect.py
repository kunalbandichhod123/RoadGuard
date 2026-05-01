from ultralytics import YOLO

# 1. Load the standard pre-trained YOLOv8 model
# This acts as our base. It will download a small file (yolov8n.pt) automatically.
model = YOLO('yolov8n.pt') 

# 2. Run a test prediction
# We use a URL image of a street so you don't have to download anything yet.
print("Running test detection...")
results = model.predict(source='https://ultralytics.com/images/bus.jpg', save=True, conf=0.5)

print("✅ Success! Check the 'runs/detect' folder in your project for the image.")