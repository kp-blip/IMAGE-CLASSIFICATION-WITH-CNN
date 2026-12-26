import argparse
import os
import sys


MODEL_PATH = os.path.join("saved_model", "cnn_model.h5")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train and run the image classifier")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the saved model")
    parser.add_argument("--predict", type=str, help="Path to an image for prediction")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    return parser.parse_args()


def should_train(args):
    return args.train or (not args.evaluate and not args.predict)


def should_evaluate(args):
    return args.evaluate or (not args.predict and not args.train) or args.train


def train_model(epochs):
    from src.train import train

    model, history = train(epochs=epochs)
    return model, history


def evaluate_model():
    if not os.path.exists(MODEL_PATH):
        return

    from src.evaluate import evaluate

    evaluate()


def predict_image(image_path):
    if not os.path.exists(MODEL_PATH):
        print("[Error] No saved model found. Run training first.")
        sys.exit(1)

    from src.predict import predict_image as run_prediction

    result = run_prediction(image_path)
    print(
        f"\n[Result] Predicted: {result['predicted_class']} "
        f"({result['confidence']:.1f}% confidence)"
    )


def main():
    args = parse_arguments()

    print("\n" + "#" * 55)
    print("   IMAGE CLASSIFICATION USING CNN")
    print("   TensorFlow / Keras + Python")
    print("#" * 55 + "\n")

    if should_train(args):
        train_model(args.epochs)

    if should_evaluate(args):
        evaluate_model()

    if args.predict:
        predict_image(args.predict)

    print("\n[Info] Pipeline complete.")


if __name__ == "__main__":
    main()
