import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


L2_WEIGHT = 1e-4


def add_convolution_block(model, filters, block_number, pool_dropout):
    block_prefix = f"conv{block_number}"
    model.add(
        layers.Conv2D(
            filters,
            (3, 3),
            padding="same",
            activation="relu",
            kernel_regularizer=regularizers.l2(L2_WEIGHT),
            name=block_prefix,
        )
    )
    model.add(layers.BatchNormalization(name=f"bn{block_number}"))
    model.add(
        layers.Conv2D(
            filters,
            (3, 3),
            padding="same",
            activation="relu",
            kernel_regularizer=regularizers.l2(L2_WEIGHT),
            name=f"{block_prefix}b",
        )
    )
    model.add(layers.BatchNormalization(name=f"bn{block_number}b"))
    model.add(layers.MaxPooling2D((2, 2), name=f"pool{block_number}"))
    model.add(layers.Dropout(pool_dropout, name=f"drop{block_number}"))


def add_classifier_head(model, num_classes):
    model.add(layers.Flatten(name="flatten"))
    model.add(
        layers.Dense(
            256,
            activation="relu",
            kernel_regularizer=regularizers.l2(L2_WEIGHT),
            name="dense1",
        )
    )
    model.add(layers.BatchNormalization(name="bn4"))
    model.add(layers.Dropout(0.5, name="drop4"))
    model.add(
        layers.Dense(
            128,
            activation="relu",
            kernel_regularizer=regularizers.l2(L2_WEIGHT),
            name="dense2",
        )
    )
    model.add(layers.Dropout(0.3, name="drop5"))
    model.add(layers.Dense(num_classes, activation="softmax", name="output"))


def build_cnn(input_shape=(32, 32, 3), num_classes=10):
    model = models.Sequential(name="CNN_Image_Classifier")
    model.add(layers.Input(shape=input_shape))

    add_convolution_block(model, 32, 1, 0.25)
    add_convolution_block(model, 64, 2, 0.25)
    add_convolution_block(model, 128, 3, 0.4)
    add_classifier_head(model, num_classes)
    return model


def compile_model(model, learning_rate=1e-3):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    cnn = compile_model(build_cnn(input_shape=(32, 32, 3), num_classes=10))
    cnn.summary()
    print(f"\n[INFO] Total parameters: {cnn.count_params():,}")
