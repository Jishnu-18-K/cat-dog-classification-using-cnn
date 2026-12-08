"""
CAT VS DOG IMAGE CLASSIFICATION USING CNN
=========================================

A single-file end-to-end deep learning project using TensorFlow/Keras.

WHAT IT DOES
------------
1. Loads cat and dog images from class folders.
2. Creates training and validation data generators.
3. Applies data augmentation to training images.
4. Builds and trains a Convolutional Neural Network (CNN).
5. Saves the trained model and training history plots.
6. Evaluates the model using a confusion matrix and classification report.
7. Predicts whether a new image contains a cat or a dog.

DATASET FOLDER FORMAT
---------------------
Cat_Dog_CNN/
    cat_dog_classifier.py
    dataset/
        cats/
            cat.1.jpg
            cat.2.jpg
            ...
        dogs/
            dog.1.jpg
            dog.2.jpg
            ...

The folder names are used as class labels. Images should be valid JPG, JPEG,
PNG, BMP, or GIF files. Keep a reasonable number of images in both folders.

INSTALLATION
------------
Python 3.9-3.12 is recommended.

    pip install tensorflow matplotlib scikit-learn pillow

TRAIN THE MODEL
---------------
    python cat_dog_classifier.py --data-dir dataset

OPTIONAL TRAINING SETTINGS
--------------------------
    python cat_dog_classifier.py --data-dir dataset --epochs 15 --batch-size 32

PREDICT A SINGLE IMAGE AFTER TRAINING
-------------------------------------
    python cat_dog_classifier.py --predict path/to/my_image.jpg

OUTPUTS
-------
The script creates an "outputs" folder containing:
    cat_dog_cnn.keras       Trained model
    training_curves.png     Training/validation accuracy and loss
    confusion_matrix.png    Confusion matrix
    classification_report.txt

NOTES
-----
- The first training run can take time, depending on the dataset and hardware.
- A GPU is optional; TensorFlow can train on a CPU.
- This is an educational baseline CNN, not a production-grade classifier.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from PIL import Image, UnidentifiedImageError


# ----------------------------- Configuration -----------------------------

IMAGE_SIZE = (128, 128)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
CLASS_NAMES = ["cats", "dogs"]
DEFAULT_OUTPUT_DIR = Path("outputs")


# ----------------------------- Utility functions --------------------------

def parse_arguments():
    """Read command-line options."""
    parser = argparse.ArgumentParser(
        description="Train a CNN to classify cat and dog images."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset"),
        help="Dataset directory containing cats/ and dogs/ folders (default: dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the trained model and evaluation outputs.",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Images per training batch.")
    parser.add_argument(
        "--predict",
        type=Path,
        help="Predict one image using the saved model instead of training.",
    )
    return parser.parse_args()


def validate_training_inputs(data_dir: Path, epochs: int, batch_size: int):
    """Check dataset folders, image counts, and training settings."""
    if epochs < 1:
        raise ValueError("Epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir.resolve()}\n"
            "Create dataset/cats and dataset/dogs, then add images."
        )

    counts = {}
    for class_name in CLASS_NAMES:
        class_dir = data_dir / class_name
        if not class_dir.exists() or not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing class folder: {class_dir}\n"
                "The dataset must contain both 'cats' and 'dogs' folders."
            )

        image_paths = [
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        counts[class_name] = len(image_paths)
        if counts[class_name] < 2:
            raise ValueError(
                f"Not enough images in '{class_name}'. Add at least 2 valid image files."
            )

    print("\nDataset image counts:")
    for class_name, count in counts.items():
        print(f"  {class_name}: {count}")
    return counts


def build_data_generators(data_dir: Path, batch_size: int):
    """Create augmented training and non-augmented validation generators."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.10,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    validation_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
    )

    common_args = {
        "directory": str(data_dir),
        "target_size": IMAGE_SIZE,
        "batch_size": batch_size,
        "class_mode": "binary",
        "classes": CLASS_NAMES,
        "subset": None,
    }

    train_generator = train_datagen.flow_from_directory(
        **{**common_args, "subset": "training"},
        shuffle=True,
        seed=42,
    )
    validation_generator = validation_datagen.flow_from_directory(
        **{**common_args, "subset": "validation"},
        shuffle=False,
    )

    if train_generator.samples == 0 or validation_generator.samples == 0:
        raise ValueError(
            "Training or validation set is empty. Add more images to both class folders."
        )

    if train_generator.class_indices != {"cats": 0, "dogs": 1}:
        raise RuntimeError(
            f"Unexpected class mapping: {train_generator.class_indices}. "
            "Expected cats=0 and dogs=1."
        )

    return train_generator, validation_generator


def build_cnn_model():
    """Build a compact CNN for binary image classification."""
    model = models.Sequential(
        [
            layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),

            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),

            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="cat_dog_cnn",
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_curves(history, output_dir: Path):
    """Save training and validation accuracy/loss curves."""
    epochs_range = range(1, len(history.history["accuracy"]) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs_range, history.history["accuracy"], label="Training Accuracy")
    axes[0].plot(epochs_range, history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, history.history["loss"], label="Training Loss")
    axes[1].plot(epochs_range, history.history["val_loss"], label="Validation Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(figure)


def evaluate_model(model, validation_generator, output_dir: Path):
    """Evaluate the model and save confusion matrix and classification report."""
    validation_generator.reset()
    probabilities = model.predict(validation_generator, verbose=1).ravel()
    predicted_labels = (probabilities >= 0.5).astype(int)
    true_labels = validation_generator.classes

    labels = [0, 1]
    display_names = ["Cat", "Dog"]
    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)

    figure, axis = plt.subplots(figsize=(6, 5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=display_names,
    )
    display.plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title("Cat vs Dog - Confusion Matrix")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=labels,
        target_names=display_names,
        zero_division=0,
    )
    report_path = output_dir / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")

    print("\nClassification Report")
    print(report)
    print(f"Confusion matrix saved to: {output_dir / 'confusion_matrix.png'}")
    print(f"Classification report saved to: {report_path}")


def predict_image(image_path: Path, model_path: Path):
    """Predict whether a single image contains a cat or dog."""
    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension '{image_path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Train the model first."
        )

    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB").resize(IMAGE_SIZE)
            image_array = np.asarray(image, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Cannot read this image file: {error}") from error

    model = tf.keras.models.load_model(model_path)
    prediction = float(model.predict(np.expand_dims(image_array, axis=0), verbose=0)[0][0])

    if prediction >= 0.5:
        label = "Dog"
        confidence = prediction
    else:
        label = "Cat"
        confidence = 1.0 - prediction

    print(f"\nPrediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")


# -------------------------------- Main -------------------------------------

def main():
    args = parse_arguments()

    try:
        # Prediction mode: load an existing model and classify one image.
        if args.predict:
            predict_image(args.predict, args.output_dir / "cat_dog_cnn.keras")
            return

        # Training mode.
        validate_training_inputs(args.data_dir, args.epochs, args.batch_size)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        print("\nPreparing image generators...")
        train_generator, validation_generator = build_data_generators(
            args.data_dir, args.batch_size
        )

        print("\nBuilding CNN model...")
        model = build_cnn_model()
        model.summary()

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(args.output_dir / "cat_dog_cnn.keras"),
                monitor="val_accuracy",
                save_best_only=True,
                mode="max",
                verbose=1,
            ),
        ]

        print("\nStarting model training...")
        history = model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=args.epochs,
            callbacks=callbacks,
        )

        # Save the best model again after restoring the best weights.
        model.save(args.output_dir / "cat_dog_cnn.keras")
        save_training_curves(history, args.output_dir)
        evaluate_model(model, validation_generator, args.output_dir)

        final_train_accuracy = history.history["accuracy"][-1] * 100
        final_val_accuracy = history.history["val_accuracy"][-1] * 100

        print("\nTraining completed.")
        print(f"Final epoch training accuracy:   {final_train_accuracy:.2f}%")
        print(f"Final epoch validation accuracy: {final_val_accuracy:.2f}%")
        print(f"All outputs saved in: {args.output_dir.resolve()}")
        print(
            "\nTo classify a new image, run:\n"
            "python cat_dog_classifier.py --predict path/to/image.jpg"
        )

    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        sys.exit(130)


if __name__ == "__main__":
    main()
