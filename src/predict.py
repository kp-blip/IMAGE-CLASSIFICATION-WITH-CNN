import json
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


MODEL_PATH = "saved_model/cnn_model.h5"
CLASS_NAMES_PATH = "saved_model/class_names.json"
IMAGE_SIZE = 32
DARK_BACKGROUND = "#0f0f1a"
ACCENT = "#6c63ff"


def load_resources(model_path=MODEL_PATH, names_path=CLASS_NAMES_PATH):
    print(f"[INFO] Loading model from {model_path} ...")
    model = tf.keras.models.load_model(model_path)
    with open(names_path, "r", encoding="utf-8") as file:
        class_names = json.load(file)
    print(f"[INFO] Classes: {class_names}")
    return model, class_names


def preprocess_image(image_path, image_size=IMAGE_SIZE):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized_image = cv2.resize(display_image, (image_size, image_size))
    normalized_image = resized_image.astype("float32") / 255.0
    image_batch = np.expand_dims(normalized_image, axis=0)
    return image_batch, display_image


def get_top_predictions(probabilities, class_names, count=3):
    top_indexes = np.argsort(probabilities)[::-1][:count]
    return [
        (class_names[index], float(probabilities[index]) * 100)
        for index in top_indexes
    ]


def print_prediction(image_path, predicted_class, confidence, top_predictions):
    print("\n" + "=" * 45)
    print("  PREDICTION RESULT")
    print("=" * 45)
    print(f"  Image           : {os.path.basename(image_path)}")
    print(f"  Predicted Class : {predicted_class.upper()}")
    print(f"  Confidence      : {confidence:.2f}%")
    print("\n  Top-3 Predictions:")

    for rank, (class_name, class_confidence) in enumerate(top_predictions, 1):
        bar = "#" * int(class_confidence / 5)
        print(
            f"    {rank}. {class_name:<15} "
            f"{class_confidence:5.1f}%  {bar}"
        )
    print("=" * 45)


def visualise_prediction(
    display_image,
    predicted_class,
    confidence,
    class_names,
    probabilities,
):
    figure = plt.figure(figsize=(14, 5), facecolor=DARK_BACKGROUND)

    image_axis = figure.add_subplot(1, 2, 1)
    image_axis.imshow(display_image)
    image_axis.set_title(
        f"Predicted: {predicted_class.upper()}\nConfidence: {confidence:.2f}%",
        color="white" if confidence >= 60 else "#ff6584",
        fontsize=13,
        fontweight="bold",
    )
    image_axis.axis("off")
    image_axis.set_facecolor(DARK_BACKGROUND)

    probability_axis = figure.add_subplot(1, 2, 2)
    probability_axis.set_facecolor(DARK_BACKGROUND)
    colors = [
        ACCENT if class_name == predicted_class else "#3a3a5e"
        for class_name in class_names
    ]
    positions = np.arange(len(class_names))
    probability_values = [probabilities[index] * 100 for index in range(len(class_names))]

    probability_axis.barh(
        positions,
        probability_values,
        color=colors,
        edgecolor="#1e1e2e",
        height=0.6,
    )
    probability_axis.set_yticks(positions)
    probability_axis.set_yticklabels(class_names, color="#aaaacc", fontsize=10)
    probability_axis.set_xlabel("Confidence (%)", color="#aaaacc")
    probability_axis.set_title(
        "Class Probabilities",
        color="white",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    probability_axis.set_xlim(0, 100)
    probability_axis.tick_params(colors="#aaaacc")
    probability_axis.spines[:].set_edgecolor("#1e1e2e")
    probability_axis.grid(
        axis="x",
        color="#1e1e2e",
        linestyle="--",
        linewidth=0.7,
    )

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    output_path = "results/prediction_result.png"
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
        facecolor=DARK_BACKGROUND,
    )
    print(f"[INFO] Prediction result saved -> {output_path}")
    plt.show()


def predict_image(
    image_path,
    model=None,
    class_names=None,
    model_path=MODEL_PATH,
    names_path=CLASS_NAMES_PATH,
    visualise=True,
):
    if model is None or class_names is None:
        model, class_names = load_resources(model_path, names_path)

    image_batch, display_image = preprocess_image(image_path)
    probabilities = model.predict(image_batch, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index]) * 100
    top_predictions = get_top_predictions(probabilities, class_names)

    print_prediction(
        image_path,
        predicted_class,
        confidence,
        top_predictions,
    )

    if visualise:
        visualise_prediction(
            display_image,
            predicted_class,
            confidence,
            class_names,
            probabilities,
        )

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "top3": top_predictions,
        "all_proba": {
            class_names[index]: float(probabilities[index]) * 100
            for index in range(len(class_names))
        },
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <image_path>")
        sys.exit(1)
    predict_image(sys.argv[1])
