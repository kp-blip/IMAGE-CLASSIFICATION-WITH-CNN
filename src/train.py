import json
import os
from datetime import datetime

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.utils import to_categorical

from src.data_preprocessing import (
    BATCH_SIZE,
    CIFAR10_CLASSES,
    get_data_generators,
    load_cifar10,
    save_class_names,
)
from src.model import build_cnn, compile_model


RESULTS_DIR = "results"
MODEL_DIR = "saved_model"
MODEL_PATH = os.path.join(MODEL_DIR, "cnn_model.h5")
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.json")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def create_callbacks():
    return [
        EarlyStopping(
            monitor="val_accuracy",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        CSVLogger(os.path.join(MODEL_DIR, "training_log.csv")),
    ]


def split_training_data(train_images, train_labels):
    return train_test_split(
        train_images,
        train_labels,
        test_size=0.1,
        random_state=42,
        stratify=train_labels,
    )


def save_training_history(history):
    history_values = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history_values, file, indent=2)


def evaluate_test_set(model, test_images, test_labels, num_classes):
    test_labels = to_categorical(test_labels, num_classes)
    test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=0)
    print(f"[RESULT] Test Accuracy : {test_accuracy * 100:.2f}%")
    print(f"[RESULT] Test Loss     : {test_loss:.4f}")


def configure_axis(axis, title, x_label, y_label):
    dark_background = "#0f0f1a"
    grid_color = "#1e1e2e"

    axis.set_facecolor(dark_background)
    axis.set_title(title, color="white", fontsize=14, fontweight="bold", pad=12)
    axis.set_xlabel(x_label, color="#aaaacc")
    axis.set_ylabel(y_label, color="#aaaacc")
    axis.tick_params(colors="#aaaacc")
    axis.spines[:].set_edgecolor(grid_color)
    axis.grid(color=grid_color, linestyle="--", linewidth=0.7)
    axis.legend(facecolor="#1e1e2e", edgecolor="#6c63ff", labelcolor="white")


def plot_training_history(history, save_dir=RESULTS_DIR):
    dark_background = "#0f0f1a"
    purple = "#6c63ff"
    pink = "#ff6584"
    epochs = range(1, len(history["accuracy"]) + 1)

    figure = plt.figure(figsize=(16, 6), facecolor=dark_background)
    grid = gridspec.GridSpec(1, 2, figure=figure)

    accuracy_axis = figure.add_subplot(grid[0])
    accuracy_axis.plot(
        epochs, history["accuracy"], color=purple, linewidth=2.5,
        label="Train Accuracy",
    )
    accuracy_axis.plot(
        epochs, history["val_accuracy"], color=pink, linewidth=2.5,
        label="Val Accuracy", linestyle="--",
    )
    accuracy_axis.fill_between(
        epochs, history["accuracy"], alpha=0.15, color=purple
    )
    accuracy_axis.fill_between(
        epochs, history["val_accuracy"], alpha=0.10, color=pink
    )
    configure_axis(
        accuracy_axis, "Model Accuracy", "Epoch", "Accuracy"
    )

    loss_axis = figure.add_subplot(grid[1])
    loss_axis.plot(
        epochs, history["loss"], color=purple, linewidth=2.5,
        label="Train Loss",
    )
    loss_axis.plot(
        epochs, history["val_loss"], color=pink, linewidth=2.5,
        label="Val Loss", linestyle="--",
    )
    loss_axis.fill_between(
        epochs, history["loss"], alpha=0.15, color=purple
    )
    loss_axis.fill_between(
        epochs, history["val_loss"], alpha=0.10, color=pink
    )
    configure_axis(loss_axis, "Model Loss", "Epoch", "Loss")

    plt.tight_layout()
    output_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(
        output_path, dpi=150, bbox_inches="tight", facecolor=dark_background
    )
    print(f"[INFO] Training curves saved -> {output_path}")
    plt.show()


def train(epochs=50, batch_size=BATCH_SIZE):
    print("=" * 55)
    print("   IMAGE CLASSIFICATION CNN - TRAINING")
    print("=" * 55)

    train_images, train_labels, test_images, test_labels = load_cifar10()
    train_split, validation_split, train_labels_split, validation_labels = (
        split_training_data(train_images, train_labels)
    )

    num_classes = len(CIFAR10_CLASSES)
    train_generator, validation_generator = get_data_generators(
        train_split,
        train_labels_split,
        validation_split,
        validation_labels,
        num_classes,
        batch_size,
    )

    model = build_cnn(
        input_shape=train_split.shape[1:],
        num_classes=num_classes,
    )
    model = compile_model(model)
    model.summary()

    print(f"\n[INFO] Training started at {datetime.now().strftime('%H:%M:%S')}")
    history = model.fit(
        train_generator,
        steps_per_epoch=len(train_split) // batch_size,
        epochs=epochs,
        validation_data=validation_generator,
        validation_steps=len(validation_split) // batch_size,
        callbacks=create_callbacks(),
        verbose=1,
    )

    save_training_history(history)
    save_class_names(CIFAR10_CLASSES)
    print("\n[INFO] Evaluating on test set...")
    evaluate_test_set(model, test_images, test_labels, num_classes)
    plot_training_history(history.history)

    print(f"\n[INFO] Model saved -> {MODEL_PATH}")
    return model, history


if __name__ == "__main__":
    train()
