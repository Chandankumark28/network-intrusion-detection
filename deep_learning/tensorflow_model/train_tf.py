"""TensorFlow / Keras dense neural network for attack-category classification.

Architecture: Input(n_features) -> Dense(256, ReLU) -> Dropout(0.3) -> Dense(128, ReLU) -> Dropout(0.3)
              -> Dense(64, ReLU) -> Dense(8, softmax)
Loss: sparse categorical cross-entropy (with clipped sqrt-balanced class weights); optimizer: Adam.
Run:  python -m deep_learning.tensorflow_model.train_tf
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras

from data_science.config import CATEGORIES, MODELS_DIR, RANDOM_STATE, ensure_dirs
from data_science.evaluation.metrics import classification_metrics, plot_confusion, update_metrics
from data_science.training.data import load_splits
from deep_learning.common import plot_history


def build_model(n_features: int, n_classes: int = len(CATEGORIES)) -> keras.Model:
    inputs = keras.Input(shape=(n_features,), name="flow_features")
    x = keras.layers.Dense(256, activation="relu")(inputs)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax", name="category")(x)
    model = keras.Model(inputs, outputs, name="nids_dnn")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main(epochs: int = 30, batch_size: int = 1024) -> None:
    ensure_dirs()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    s = load_splits()
    model = build_model(s.X_train.shape[1])
    model.summary()
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]
    t0 = time.time()
    hist = model.fit(
        s.X_train, s.y_train, validation_data=(s.X_val, s.y_val), epochs=epochs, batch_size=batch_size,
        class_weight=s.class_weights, callbacks=callbacks, verbose=2,
    )
    train_time = time.time() - t0
    plot_history(hist.history["loss"], hist.history["val_loss"], hist.history["accuracy"], hist.history["val_accuracy"],
                 "TensorFlow/Keras DNN", "dl_tf_dnn_history.png")

    val = classification_metrics(s.y_val, model.predict(s.X_val, batch_size=8192, verbose=0))
    t0 = time.time()
    proba = model.predict(s.X_test, batch_size=8192, verbose=0)
    infer = time.time() - t0
    test = classification_metrics(s.y_test, proba)
    plot_confusion(test["confusion_matrix"], "TensorFlow DNN - test confusion matrix", "cm_tf_dnn.png")
    model.save(MODELS_DIR / "tf_dnn.keras")
    update_metrics("models", "tf_dnn", {
        "task": "classification", "framework": "tensorflow/keras", "artifact": "tf_dnn.keras",
        "architecture": "Dense256-Drop0.3-Dense128-Drop0.3-Dense64-Softmax8",
        "epochs_trained": len(hist.history["loss"]), "train_seconds": round(train_time, 1),
        "inference_ms_per_1k": round(1000 * infer / len(s.X_test) * 1000, 3),
        "validation": val, "test": test,
    })
    print(f"[tf_dnn] val macro-F1={val['f1_macro']:.4f} test macro-F1={test['f1_macro']:.4f} acc={test['accuracy']:.4f}")


if __name__ == "__main__":
    main()
