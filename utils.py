import numpy as np
from tensorflow.keras.models import load_model
import cv2

model = load_model("model.h5")

classes = ["overripe", "ripe", "unripe"]

def predict_image(img):
    img = cv2.resize(img, (128,128))
    img = img / 255.0
    img = np.reshape(img, (1,128,128,3))

    pred = model.predict(img)
    class_index = np.argmax(pred)

    label = classes[class_index]

    # Logic
    if label == "ripe":
        ripeness = "Ripe 🍎"
        cultivation = "Suitable for Cultivation 🌱"
    elif label == "unripe":
        ripeness = "Unripe 🍏"
        cultivation = "Not Suitable Yet ⏳"
    else:
        ripeness = "Overripe 🍌"
        cultivation = "Not Suitable ❌"

    return ripeness, cultivation