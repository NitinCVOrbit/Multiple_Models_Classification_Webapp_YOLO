from ultralytics import YOLO
import os

def classifier(image, weights, class_names):

    weights_path = os.path.join(os.path.dirname(__file__),"..","Weights",f"{weights}")

    # Load trained classification model
    model = YOLO(weights_path)

    # Perform classification inference
    results = model(image)  # returns a list with one result
    result = results[0]

    # Get predicted class name
    class_id = int(result.probs.top1)
    label = class_names[class_id]
    confidence = result.probs.top1conf.item()

    return label, confidence   

