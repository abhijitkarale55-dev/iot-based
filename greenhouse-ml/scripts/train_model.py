import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras


FEATURE_COLUMNS = [
    "soilADC",
    "humidity",
    "temp",
    "gasADC",
    "hour_of_day",
    "motion",
]


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def build_model(input_dim: int) -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(12, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def save_scaler_params(scaler: StandardScaler, out_dir: str) -> None:
    params = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "var": scaler.var_.tolist(),
        "n_features_in": int(scaler.n_features_in_),
        "feature_names": FEATURE_COLUMNS,
    }
    with open(os.path.join(out_dir, "scaler_params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)


def convert_to_tflite(model: keras.Model, Xrep: np.ndarray, out_dir: str, quant: str) -> None:
    # Always export a float model
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float_tflite = converter.convert()
    with open(os.path.join(out_dir, "model_float.tflite"), "wb") as f:
        f.write(float_tflite)

    if quant.lower() == "int8":
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        def representative_data_gen():
            for i in range(min(200, len(Xrep))):
                yield [Xrep[i : i + 1].astype(np.float32)]

        converter.representative_dataset = representative_data_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        int8_tflite = converter.convert()
        with open(os.path.join(out_dir, "model_quant.tflite"), "wb") as f:
            f.write(int8_tflite)


def main():
    parser = argparse.ArgumentParser(description="Train TinyML model for greenhouse irrigation")
    parser.add_argument("--csv", type=str, required=True, help="Path to input CSV")
    parser.add_argument("--out", type=str, default="models", help="Output directory for artifacts")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--quant", type=str, default="int8", choices=["float", "int8"])
    args = parser.parse_args()

    ensure_dir(args.out)

    df = pd.read_csv(args.csv)
    X = df[FEATURE_COLUMNS].values.astype(np.float32)
    y = df["water_needed"].values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Save scaler for deployment
    save_scaler_params(scaler, args.out)
    joblib.dump(scaler, os.path.join(args.out, "scaler.pkl"))

    model = build_model(X_train_s.shape[1])
    history = model.fit(
        X_train_s,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_test_s, y_test),
        verbose=2,
    )

    loss, acc = model.evaluate(X_test_s, y_test, verbose=0)
    print(f"Test accuracy: {acc:.4f}, loss: {loss:.4f}")

    # Save Keras model
    model.save(os.path.join(args.out, "model.h5"))

    # Export TFLite models
    convert_to_tflite(model, X_train_s.astype(np.float32), args.out, args.quant)

    # Also emit a convenience header for scaler params
    means = scaler.mean_.tolist()
    scales = scaler.scale_.tolist()
    header_lines = [
        "#pragma once",
        "// Auto-generated scaler parameters. Update your ESP32 project with these values.",
        f"static const int SCALER_NUM_FEATURES = {len(means)};",
        "static const float SCALER_MEAN[SCALER_NUM_FEATURES] = {" + ", ".join(f"{m:.6f}" for m in means) + "};",
        "static const float SCALER_STD[SCALER_NUM_FEATURES] = {" + ", ".join(f"{s:.6f}" for s in scales) + "};",
        "// Feature order: soilADC, humidity, temp, gasADC, hour_of_day, motion",
    ]
    with open(os.path.join(args.out, "scaler_params.h"), "w", encoding="utf-8") as f:
        f.write("\n".join(header_lines) + "\n")


if __name__ == "__main__":
    main()

