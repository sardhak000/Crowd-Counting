import cv2
import torch
import torchvision.transforms as T
import torchvision
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Load the pre-trained Faster R-CNN model
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()

# Function to get predictions from model
def get_prediction(img_path, threshold=0.8):
    img = Image.open(img_path).convert("RGB")
    transform = T.Compose([T.ToTensor()])
    img_tensor = transform(img)

    with torch.no_grad():
        predictions = model([img_tensor])

    pred_classes = predictions[0]['labels'].numpy()
    pred_boxes = predictions[0]['boxes'].numpy()
    pred_scores = predictions[0]['scores'].numpy()

    # Filter predictions based on threshold
    filtered_indices = [i for i, score in enumerate(pred_scores) if score > threshold]
    boxes = pred_boxes[filtered_indices]
    classes = pred_classes[filtered_indices]

    # Class 1 is "person" in COCO dataset
    head_count = sum(1 for c in classes if c == 1)
    return head_count, boxes, classes

# Function to process and display results
def count_crowd(img_path):
    head_count, boxes, classes = get_prediction(img_path, threshold=0.8)
    print(f"Total People Detected: {head_count}")

    image = cv2.imread(img_path)
    for i in range(len(boxes)):
        if classes[i] == 1:  # Only draw boxes for person class
            x1, y1, x2, y2 = map(int, boxes[i])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(image, f"Total Heads: {head_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show result
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(12, 8))
    plt.imshow(image_rgb)
    plt.axis('off')
    plt.title("Crowd Counting Result")
    plt.show()

# --- Main Execution ---
if __name__ == "__main__":
    image_path = input("Enter full path to the image: ").strip()
    count_crowd(image_path)