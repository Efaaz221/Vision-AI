import tensorflow as tf
import numpy as np
from PIL import Image

class_names = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
               'Dog', 'Frog', 'Horse', 'Ship', 'Truck']

def predict_image(model_path, img_path):
    model = tf.keras.models.load_model(model_path)
    img = Image.open(img_path).resize((32, 32))
    img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
    predictions = model.predict(img_array)
    pred_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions)
    return pred_class, confidence

if _name_ == "_main_":
    label, conf = predict_image("../models/custom_cnn.h5", "../sample_images/sample1.jpg")
    print(f"Predicted: {label} ({conf*100:.2f}%)")