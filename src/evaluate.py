import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.utils import to_categorical

from src.data_preprocessing import (
    CIFAR10_CLASSES,
    load_cifar10,
    load_class_names,
)


RESULTS_DIR = "results"
MODEL_PATH = "saved_model/cnn_model.h5"
DARK_BACKGROUND = "#0f0f1a"
ACCENT = "#6c63ff"

os.makedirs(RESULTS_DIR, exist_ok=True)


def get_class_names():
    try:
        return load_class_names()
    except (FileNotFoundError, OSError, ValueError):
        return CIFAR10_CLASSES


def plot_confusion_matrix(true_labels, predicted_labels, class_names):
    raw_matrix = confusion_matrix(true_labels, predicted_labels)
    normalized_matrix = raw_matrix.astype("float") / raw_matrix.sum(axis=1)[:, np.newaxis]

    figure, axes = plt.subplots(1, 2, figsize=(20, 8), facecolor=DARK_BACKGROUND)
    matrix_views = [
        (raw_matrix, "Confusion Matrix (Raw Counts)", "d"),
        (normalized_matrix, "Confusion Matrix (Normalized)", ".2f"),
    ]

    for axis, (matrix, title, number_format) in zip(axes, matrix_views):
        axis.set_facecolor(DARK_BACKGROUND)
        sns.heatmap(
            matrix,
            annot=True,
            fmt=number_format,
            cmap="rocket",
            ax=axis,
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            linecolor="#1e1e2e",
            cbar_kws={"shrink": 0.8},
        )
        axis.set_title(title, color="white", fontsize=13, fontweight="bold", pad=15)
        axis.set_xlabel("Predicted Label", color="#aaaacc", fontsize=11)
        axis.set_ylabel("True Label", color="#aaaacc", fontsize=11)
        axis.tick_params(colors="#aaaacc", labelsize=9)

    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=DARK_BACKGROUND)
    print(f"[INFO] Confusion matrix saved -> {output_path}")
    plt.show()


def calculate_per_class_accuracy(true_labels, predicted_labels, num_classes):
    accuracy_values = []
    for class_index in range(num_classes):
        class_mask = true_labels == class_index
        accuracy_values.append(
            accuracy_score(true_labels[class_mask], predicted_labels[class_mask]) * 100
        )
    return accuracy_values


def plot_per_class_accuracy(true_labels, predicted_labels, class_names):
    accuracy_values = calculate_per_class_accuracy(
        true_labels, predicted_labels, len(class_names)
    )
    colors = [ACCENT if value >= 70 else "#ff6584" for value in accuracy_values]

    figure, axis = plt.subplots(figsize=(14, 6), facecolor=DARK_BACKGROUND)
    axis.set_facecolor(DARK_BACKGROUND)
    bars = axis.bar(
        class_names,
        accuracy_values,
        color=colors,
        edgecolor="#1e1e2e",
        width=0.6,
    )

    for bar, value in zip(bars, accuracy_values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            color="white",
            fontsize=9,
        )

    mean_accuracy = np.mean(accuracy_values)
    axis.set_ylim(0, 110)
    axis.set_title(
        "Per-Class Accuracy",
        color="white",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    axis.set_xlabel("Class", color="#aaaacc")
    axis.set_ylabel("Accuracy (%)", color="#aaaacc")
    axis.tick_params(colors="#aaaacc")
    axis.spines[:].set_edgecolor("#1e1e2e")
    axis.axhline(
        y=mean_accuracy,
        color="#ffbe76",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean: {mean_accuracy:.1f}%",
    )
    axis.legend(facecolor="#1e1e2e", edgecolor=ACCENT, labelcolor="white")
    axis.grid(axis="y", color="#1e1e2e", linestyle="--", linewidth=0.7)

    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, "per_class_accuracy.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=DARK_BACKGROUND)
    print(f"[INFO] Per-class accuracy saved -> {output_path}")
    plt.show()


def plot_wrong_predictions(
    test_images,
    true_labels,
    predicted_labels,
    predicted_probabilities,
    class_names,
    count=16,
):
    wrong_indexes = np.where(true_labels != predicted_labels)[0]
    sample_indexes = wrong_indexes[:count]

    figure, axes = plt.subplots(4, 4, figsize=(14, 14), facecolor=DARK_BACKGROUND)
    figure.suptitle(
        "Misclassified Images",
        color="white",
        fontsize=16,
        fontweight="bold",
        y=1.01,
    )

    for axis, image_index in zip(axes.flatten(), sample_indexes):
        axis.imshow(test_images[image_index])
        confidence = predicted_probabilities[image_index][predicted_labels[image_index]] * 100
        axis.set_title(
            f"True: {class_names[true_labels[image_index]]}\n"
            f"Pred: {class_names[predicted_labels[image_index]]} ({confidence:.0f}%)",
            color="#ff6584",
            fontsize=8,
            fontweight="bold",
        )
        axis.axis("off")

    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, "wrong_predictions.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=DARK_BACKGROUND)
    print(f"[INFO] Wrong predictions saved -> {output_path}")
    plt.show()


def evaluate(model_path=MODEL_PATH):
    print("=" * 55)
    print("   IMAGE CLASSIFICATION CNN - EVALUATION")
    print("=" * 55)

    print(f"[INFO] Loading model from {model_path} ...")
    model = tf.keras.models.load_model(model_path)
    _, _, test_images, test_labels = load_cifar10()
    class_names = get_class_names()
    test_labels_categorical = to_categorical(test_labels, len(class_names))

    loss, accuracy = model.evaluate(
        test_images, test_labels_categorical, verbose=0
    )
    print(f"\n[RESULT] Test Accuracy : {accuracy * 100:.2f}%")
    print(f"[RESULT] Test Loss     : {loss:.4f}\n")

    predicted_probabilities = model.predict(test_images, verbose=0)
    predicted_labels = np.argmax(predicted_probabilities, axis=1)

    print("[INFO] Classification Report:")
    print(
        classification_report(
            test_labels,
            predicted_labels,
            target_names=class_names,
        )
    )

    plot_confusion_matrix(test_labels, predicted_labels, class_names)
    plot_per_class_accuracy(test_labels, predicted_labels, class_names)
    plot_wrong_predictions(
        test_images,
        test_labels,
        predicted_labels,
        predicted_probabilities,
        class_names,
    )
    return accuracy, loss


if __name__ == "__main__":
    evaluate()
