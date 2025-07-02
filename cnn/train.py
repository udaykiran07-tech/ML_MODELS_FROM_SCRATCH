"""
Training script for CNN implementation on image classification tasks.
"""

import numpy as np
import matplotlib.pyplot as plt
from .cnn import CNN, create_simple_cnn
from .layers import Conv2D, MaxPool2D, Flatten, Dense


def load_mnist_for_cnn():
    """
    Load and preprocess MNIST data for CNN training
    """
    try:
        from sklearn.datasets import fetch_openml

        print("Loading MNIST dataset for CNN...")
        mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
        X, y = mnist.data, mnist.target.astype(int)

        # Reshape to image format (28x28x1)
        X = X.reshape(-1, 28, 28, 1) / 255.0

        # Split into train and test sets
        X_train, X_test = X[:60000], X[60000:]
        y_train, y_test = y[:60000], y[60000:]

        # Convert labels to one-hot encoding
        y_train_onehot = np.eye(10)[y_train]
        y_test_onehot = np.eye(10)[y_test]

        print(f"Training set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")

        return (X_train, y_train_onehot, y_train), (X_test, y_test_onehot, y_test)

    except ImportError:
        print("scikit-learn not available. Generating synthetic data...")
        return generate_synthetic_image_data()


def generate_synthetic_image_data():
    """
    Generate synthetic image data for demonstration
    """
    print("Generating synthetic image data...")

    np.random.seed(42)
    n_train, n_test = 5000, 1000
    height, width, channels = 28, 28, 1
    num_classes = 10

    # Generate random images
    X_train = np.random.rand(n_train, height, width, channels)
    X_test = np.random.rand(n_test, height, width, channels)

    # Generate labels with some structure
    y_train = np.random.randint(0, num_classes, n_train)
    y_test = np.random.randint(0, num_classes, n_test)

    # Add some pattern to make learning possible
    for i in range(len(X_train)):
        class_id = y_train[i]
        # Add pattern based on class
        X_train[i, 10:18, 10:18, 0] += class_id * 0.1

    for i in range(len(X_test)):
        class_id = y_test[i]
        X_test[i, 10:18, 10:18, 0] += class_id * 0.1

    # Normalize
    X_train = np.clip(X_train, 0, 1)
    X_test = np.clip(X_test, 0, 1)

    # One-hot encode
    y_train_onehot = np.eye(num_classes)[y_train]
    y_test_onehot = np.eye(num_classes)[y_test]

    print(f"Synthetic training set shape: {X_train.shape}")
    print(f"Synthetic test set shape: {X_test.shape}")

    return (X_train, y_train_onehot, y_train), (X_test, y_test_onehot, y_test)


def create_advanced_cnn():
    """
    Create a more advanced CNN architecture
    """
    model = CNN(learning_rate=0.001, optimizer='adam', loss='categorical_crossentropy')

    # First convolutional block
    model.add(Conv2D(filters=32, kernel_size=3, activation='relu'))
    model.add(Conv2D(filters=32, kernel_size=3, activation='relu'))
    model.add(MaxPool2D(pool_size=2))

    # Second convolutional block
    model.add(Conv2D(filters=64, kernel_size=3, activation='relu'))
    model.add(Conv2D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPool2D(pool_size=2))

    # Third convolutional block
    model.add(Conv2D(filters=128, kernel_size=3, activation='relu'))
    model.add(MaxPool2D(pool_size=2))

    # Fully connected layers
    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(10, activation='softmax'))

    return model


def plot_training_history(loss_history, title="CNN Training Loss"):
    """Plot training loss over epochs"""
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history)
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_sample_images_cnn(X, y, y_pred=None, n_samples=16):
    """Plot sample images with predictions"""
    indices = np.random.choice(len(X), n_samples, replace=False)

    rows, cols = 4, 4
    fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
    axes = axes.ravel()

    for i, idx in enumerate(indices):
        # Extract image
        if X.shape[-1] == 1:
            image = X[idx, :, :, 0]
        else:
            image = X[idx]

        # Get labels
        true_label = y[idx] if y_pred is None else np.argmax(y[idx])

        # Plot image
        axes[i].imshow(image, cmap='gray')

        if y_pred is not None:
            pred_label = np.argmax(y_pred[idx])
            confidence = np.max(y_pred[idx])
            title = f'True: {true_label}, Pred: {pred_label}\nConf: {confidence:.2f}'
        else:
            title = f'Label: {true_label}'

        axes[i].set_title(title, fontsize=10)
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()


def evaluate_cnn_model(model, X_test, y_test_onehot, y_test):
    """Evaluate CNN model performance"""
    print("\nEvaluating CNN model...")

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    test_loss, test_accuracy = model.evaluate(X_test, y_test_onehot)

    # Per-class analysis
    y_pred_classes = np.argmax(y_pred, axis=1)

    print(f"\nTest Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    # Confusion matrix analysis
    print(f"\nPer-class accuracy:")
    for class_id in range(10):
        class_mask = (y_test == class_id)
        if np.sum(class_mask) > 0:
            class_accuracy = np.mean(y_pred_classes[class_mask] == class_id)
            print(f"Class {class_id}: {class_accuracy:.3f} ({np.sum(class_mask)} samples)")

    return y_pred


def train_cnn_simple():
    """Train a simple CNN model"""
    print("Training Simple CNN Model")
    print("=" * 50)

    # Load data
    (X_train, y_train_onehot, y_train), (X_test, y_test_onehot, y_test) = load_mnist_for_cnn()

    # Use subset for faster training
    n_train_samples = 5000
    if len(X_train) > n_train_samples:
        print(f"Using subset of {n_train_samples} training samples...")
        indices = np.random.choice(len(X_train), n_train_samples, replace=False)
        X_train = X_train[indices]
        y_train_onehot = y_train_onehot[indices]
        y_train = y_train[indices]

    # Create simple model
    model = create_simple_cnn((28, 28, 1), 10)

    print("\nSimple CNN Architecture:")
    print("Conv2D(32, 3x3, ReLU) -> MaxPool2D(2x2)")
    print("Conv2D(64, 3x3, ReLU) -> MaxPool2D(2x2)")
    print("Flatten -> Dense(128, ReLU) -> Dense(10, Softmax)")

    # Train model
    print("\nTraining simple CNN...")
    model.fit(
        X_train, y_train_onehot,
        epochs=20,
        batch_size=64,
        validation_data=(X_test[:1000], y_test_onehot[:1000]),
        verbose=True
    )

    # Evaluate
    y_pred = evaluate_cnn_model(model, X_test[:1000], y_test_onehot[:1000], y_test[:1000])

    # Plot results
    plot_training_history(model.loss_history, "Simple CNN Training Loss")
    plot_sample_images_cnn(X_test[:100], y_test_onehot[:100], y_pred[:100])

    return model


def train_cnn_advanced():
    """Train an advanced CNN model"""
    print("\nTraining Advanced CNN Model")
    print("=" * 50)

    # Load data
    (X_train, y_train_onehot, y_train), (X_test, y_test_onehot, y_test) = load_mnist_for_cnn()

    # Use subset for reasonable training time
    n_train_samples = 3000
    if len(X_train) > n_train_samples:
        print(f"Using subset of {n_train_samples} training samples...")
        indices = np.random.choice(len(X_train), n_train_samples, replace=False)
        X_train = X_train[indices]
        y_train_onehot = y_train_onehot[indices]
        y_train = y_train[indices]

    # Create advanced model
    model = create_advanced_cnn()

    print("\nAdvanced CNN Architecture:")
    print("Conv2D(32,3x3) -> Conv2D(32,3x3) -> MaxPool2D(2x2)")
    print("Conv2D(64,3x3) -> Conv2D(64,3x3) -> MaxPool2D(2x2)")
    print("Conv2D(128,3x3) -> MaxPool2D(2x2)")
    print("Flatten -> Dense(256) -> Dense(128) -> Dense(10)")

    # Train model
    print("\nTraining advanced CNN...")
    model.fit(
        X_train, y_train_onehot,
        epochs=15,
        batch_size=32,
        validation_data=(X_test[:500], y_test_onehot[:500]),
        verbose=True
    )

    # Evaluate
    y_pred = evaluate_cnn_model(model, X_test[:500], y_test_onehot[:500], y_test[:500])

    # Plot results
    plot_training_history(model.loss_history, "Advanced CNN Training Loss")

    return model


def main():
    """Main training function"""
    print("CNN Implementation Training Examples")
    print("=" * 60)

    # Train simple CNN
    simple_model = train_cnn_simple()

    # Train advanced CNN
    advanced_model = train_cnn_advanced()

    print("\nCNN training completed successfully!")
    print("Both simple and advanced models have been trained.")

    return simple_model, advanced_model


if __name__ == "__main__":
    simple_model, advanced_model = main()
