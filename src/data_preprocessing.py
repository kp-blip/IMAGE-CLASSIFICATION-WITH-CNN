import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
IMG_SIZE = 128
BATCH_SIZE = 32
NUM_CLASSES = 10


def load_cifar10():
    print("[INFO] Loading CIFAR-10 dataset...")
    (train_images, train_labels), (test_images, test_labels) = cifar10.load_data()

    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0
    train_labels = train_labels.flatten()
    test_labels = test_labels.flatten()

    print(f"[INFO] Training samples : {train_images.shape[0]}")
    print(f"[INFO] Testing samples  : {test_images.shape[0]}")
    print(f"[INFO] Image shape      : {train_images.shape[1:]}")
    print(f"[INFO] Classes          : {CIFAR10_CLASSES}")
    return train_images, train_labels, test_images, test_labels


def load_custom_dataset(dataset_path, img_size=IMG_SIZE):
    classes = sorted(
        name for name in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, name))
    )
    images = []
    labels = []

    print(f"[INFO] Loading custom dataset from: {dataset_path}")
    print(f"[INFO] Detected classes: {classes}")

    for label, class_name in enumerate(classes):
        class_path = os.path.join(dataset_path, class_name)
        for image_name in os.listdir(class_path):
            image_path = os.path.join(class_path, image_name)
            image = cv2.imread(image_path)
            if image is None:
                continue

            image = cv2.resize(image, (img_size, img_size))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(image)
            labels.append(label)

    image_array = np.array(images, dtype="float32") / 255.0
    label_array = np.array(labels, dtype="int32")

    print(f"[INFO] Total images loaded: {len(image_array)}")
    return image_array, label_array, classes


def get_data_generators(
    train_images,
    train_labels,
    validation_images,
    validation_labels,
    num_classes,
    batch_size=BATCH_SIZE,
):
    train_labels = to_categorical(train_labels, num_classes)
    validation_labels = to_categorical(validation_labels, num_classes)

    train_generator = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    validation_generator = ImageDataGenerator()

    train_flow = train_generator.flow(
        train_images, train_labels, batch_size=batch_size
    )
    validation_flow = validation_generator.flow(
        validation_images, validation_labels, batch_size=batch_size
    )
    return train_flow, validation_flow


def visualize_samples(images, labels, class_names, n_samples=16, save_path=None):
    figure, axes = plt.subplots(4, 4, figsize=(12, 12))
    figure.patch.set_facecolor("#0f0f1a")
    indices = np.random.choice(len(images), n_samples, replace=False)

    for axis, index in zip(axes.flatten(), indices):
        axis.imshow(images[index])
        axis.set_title(
            class_names[labels[index]],
            color="white",
            fontsize=10,
            fontweight="bold",
        )
        axis.axis("off")
        for spine in axis.spines.values():
            spine.set_edgecolor("#6c63ff")

    plt.suptitle(
        "Sample Training Images",
        color="white",
        fontsize=16,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
        print(f"[INFO] Sample grid saved -> {save_path}")
    plt.show()


def save_class_names(class_names, path="saved_model/class_names.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(class_names, file)
    print(f"[INFO] Class names saved -> {path}")


def load_class_names(path="saved_model/class_names.json"):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


if __name__ == "__main__":
    train_images, train_labels, test_images, test_labels = load_cifar10()
    train_split, validation_split, train_labels_split, validation_labels = train_test_split(
        train_images,
        train_labels,
        test_size=0.1,
        random_state=42,
        stratify=train_labels,
    )
    print(
        f"[INFO] Train: {train_split.shape}, "
        f"Val: {validation_split.shape}, Test: {test_images.shape}"
    )
    visualize_samples(
        train_split,
        train_labels_split,
        CIFAR10_CLASSES,
        save_path="results/sample_images.png",
    )
