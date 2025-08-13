import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from preprocess import load_data

if _name_ == "_main_":
    _, (x_test, y_test) = load_data()
    model = tf.keras.models.load_model("../models/custom_cnn.h5")
    predictions = model.predict(x_test)
    y_pred = np.argmax(predictions, axis=1)

    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))