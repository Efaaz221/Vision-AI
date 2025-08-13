import tensorflow as tf
from preprocess import load_data

if _name_ == "_main_":
    (x_train, y_train), (x_test, y_test) = load_data()
    base_model = tf.keras.applications.MobileNetV2(input_shape=(32, 32, 3),
                                                   include_top=False,
                                                   weights='imagenet')
    base_model.trainable = False
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
    model.save("../models/mobilenetv2.h5")