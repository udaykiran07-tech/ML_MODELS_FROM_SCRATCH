"""
MNIST digit classification using our neural network implementation from scratch.
"""

import numpy as np
import matplotlib.pyplot as plt
from .nn import NeuralNetwork
from .layers import Dense, Dropout, BatchNormalization


def load_mnist_data():
    """
    Load MNIST data from scikit-learn
    Returns preprocessed training and test sets
    """
    try:
        from sklearn.datasets import fetch_openml

        # Load MNIST data
        print("Loading MNIST dataset...")
        mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
        X, y = mnist.data, mnist.target.astype(int)

        # Normalize pixel values to [0, 1]
        X = X / 255.0

        # Split into train and test sets
        X_train, X_test = X[:60000], X[60000:]
        y_train, y_test = y[:60000], y[60000:]

        # Convert labels to one-hot encoding
        y_train_onehot = np.eye(10)[y_train]
        y_test_onehot = np.eye(10)[y_test]

        print(f"Training set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        print(f"Number of classes: {len(np.unique(y_train))}")

        return (X_train, y_train_onehot, y_train), (X_test, y_test_onehot, y_test)

    except ImportError:
        print("scikit-learn not available. Generating synthetic data for demonstration.")
        return generate_synthetic_mnist_data()


def generate_synthetic_mnist_data():
    """
    Generate synthetic MNIST-like data for demonstration purposes
    """
    print("Generating synthetic MNIST-like data...")

    # Create synthetic data
    np.random.seed(42)
    n_train, n_test = 10000, 2000

    # Generate random images with some structure
    X_train = np.random.rand(n_train, 784)
    X_test = np.random.rand(n_test, 784)

    # Generate labels based on some pattern in the data
    y_train = (np.sum(X_train[:, :400], axis=1) > 200).astype(int) * 5 + \
              (np.sum(X_train[:, 400:], axis=1) > 192).astype(int) * 3
    y_train = y_train % 10

    y_test = (np.sum(X_test[:, :400], axis=1) > 200).astype(int) * 5 + \
             (np.sum(X_test[:, 400:], axis=1) > 192).astype(int) * 3
    y_test = y_test % 10

    # One-hot encode
    y_train_onehot = np.eye(10)[y_train]
    y_test_onehot = np.eye(10)[y_test]

    print(f"Synthetic training set shape: {X_train.shape}")
    print(f"Synthetic test set shape: {X_test.shape}")

    return (X_train, y_train_onehot, y_train), (X_test, y_test_onehot, y_test)


def create_mnist_model():
    """
    Create a neural network model for MNIST classification
    """
    model = NeuralNetwork(
        learning_rate=0.001,
        optimizer='adam',
        loss='categorical_crossentropy'
    )

    # Build the architecture
    model.add(Dense(128, activation='relu', input_dim=784))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(10, activation='softmax'))

    return model


def plot_training_history(loss_history, title="Training Loss"):
    """Plot training loss over epochs"""
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history)
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_sample_predictions(X_test, y_test, y_pred, n_samples=10):
    """Plot sample predictions with true labels"""
    indices = np.random.choice(len(X_test), n_samples, replace=False)

    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()

    for i, idx in enumerate(indices):
        # Reshape image to 28x28
        image = X_test[idx].reshape(28, 28)

        # Get predictions
        true_label = y_test[idx]
        pred_label = np.argmax(y_pred[idx])
        confidence = np.max(y_pred[idx])

        # Plot image
        axes[i].imshow(image, cmap='gray')
        axes[i].set_title(f'True: {true_label}, Pred: {pred_label}\nConf: {confidence:.2f}')
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()


def evaluate_model(model, X_test, y_test_onehot, y_test):
    """Evaluate model performance"""
    print("\nEvaluating model...")

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    test_loss, test_accuracy = model.evaluate(X_test, y_test_onehot)

    # Per-class accuracy
    y_pred_classes = np.argmax(y_pred, axis=1)

    print(f"\nTest Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    # Confusion matrix-like analysis
    print(f"\nPer-class accuracy:")
    for class_id in range(10):
        class_mask = (y_test == class_id)
        if np.sum(class_mask) > 0:
            class_accuracy = np.mean(y_pred_classes[class_mask] == class_id)
            print(f"Class {class_id}: {class_accuracy:.3f} ({np.sum(class_mask)} samples)")

    return y_pred


def train_mnist():
    """
    Main training function for MNIST classification
    """
    print("MNIST Digit Classification with Neural Network from Scratch")
    print("=" * 60)

    # Load data
    (X_train, y_train_onehot, y_train), (X_test, y_test_onehot, y_test) = load_mnist_data()

    # Use a subset for faster training (optional)
    n_train_samples = 10000
    if len(X_train) > n_train_samples:
        print(f"Using subset of {n_train_samples} training samples for faster training...")
        indices = np.random.choice(len(X_train), n_train_samples, replace=False)
        X_train = X_train[indices]
        y_train_onehot = y_train_onehot[indices]
        y_train = y_train[indices]

    # Create model
    print("\nCreating neural network model...")
    model = create_mnist_model()

    print("Model architecture:")
    print("Input Layer: 784 neurons (28x28 pixels)")
    print("Hidden Layer 1: 128 neurons (ReLU) + Dropout(0.2)")
    print("Hidden Layer 2: 64 neurons (ReLU) + Dropout(0.2)")
    print("Output Layer: 10 neurons (Softmax)")

    # Train model
    print("\nTraining model...")
    model.fit(
        X_train, y_train_onehot,
        epochs=50,
        batch_size=128,
        validation_data=(X_test, y_test_onehot),
        verbose=True
    )

    # Evaluate model
    y_pred = evaluate_model(model, X_test, y_test_onehot, y_test)

    # Plot training history
    plot_training_history(model.loss_history, "MNIST Training Loss")

    # Plot sample predictions
    plot_sample_predictions(X_test, y_test, y_pred)

    return model


if __name__ == "__main__":
    # Run MNIST training
    trained_model = train_mnist()

    print("\nTraining completed successfully!")
    print("The model can now be used for digit classification.")
