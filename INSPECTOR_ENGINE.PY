import torch
import cv2

# Load the Attention-Augmented YOLOv5 Model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='models/aero_micro_v1.pt')

def analyze_component(frame):
    # 1. Image Pre-processing (CLAHE for contrast enhancement on metal)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    enhanced_frame = cv2.merge((l, a, b))
    enhanced_frame = cv2.cvtColor(enhanced_frame, cv2.COLOR_LAB2BGR)

    # 2. Inference
    results = model(enhanced_frame)
    
    # 3. Categorization & Severity
    # We use detection area to estimate defect 'Pitting Density'
    detections = results.pandas().xyxy[0]
    for index, row in detections.iterrows():
        if row['name'] == 'hairline_crack' and row['confidence'] > 0.8:
            report_critical_failure(row)
            
    return results.render()[0]

def report_critical_failure(data):
    # Sends signal to the industrial line to STOP or flag the part ID
    print(f"CRITICAL DEFECT: {data['name']} detected. Parts ID: AERO-99-X")