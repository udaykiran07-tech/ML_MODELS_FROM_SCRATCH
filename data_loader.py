"""
Data loading utilities and sample datasets for testing ML algorithms.
"""

import numpy as np
import os


def download_mnist():
    """
    Instructions for downloading MNIST dataset
    """
    instructions = """
    To download MNIST dataset, you can use one of the following methods:

    1. Using scikit-learn:
       ```python
       from sklearn.datasets import fetch_openml
       mnist = fetch_openml('mnist_784', version=1, as_frame=False)
       X, y = mnist.data, mnist.target
       ```

    2. Using TensorFlow/Keras:
       ```python
       import tensorflow as tf
       (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
       ```

    3. Direct download from http://yann.lecun.com/exdb/mnist/

    The dataset will be automatically downloaded and cached locally.
    """
    print(instructions)


def generate_linear_data(n_samples=100, n_features=1, noise=0.1, random_state=None):
    """
    Generate synthetic linear regression data

    Parameters:
    -----------
    n_samples : int, default=100
        Number of samples
    n_features : int, default=1
        Number of features
    noise : float, default=0.1
        Standard deviation of noise
    random_state : int, default=None
        Random seed

    Returns:
    --------
    X : array, shape = [n_samples, n_features]
        Feature matrix
    y : array, shape = [n_samples]
        Target values
    """
    if random_state is not None:
        np.random.seed(random_state)

    X = np.random.randn(n_samples, n_features)

    # Generate true weights
    true_weights = np.random.randn(n_features)
    true_bias = np.random.randn()

    # Generate targets with noise
    y = np.dot(X, true_weights) + true_bias + np.random.randn(n_samples) * noise

    return X, y


def generate_classification_data(n_samples=200, n_features=2, n_classes=2, 
                               class_sep=1.0, random_state=None):
    """
    Generate synthetic classification data

    Parameters:
    -----------
    n_samples : int, default=200
        Number of samples
    n_features : int, default=2
        Number of features
    n_classes : int, default=2
        Number of classes
    class_sep : float, default=1.0
        Class separation (higher = more separated)
    random_state : int, default=None
        Random seed

    Returns:
    --------
    X : array, shape = [n_samples, n_features]
        Feature matrix
    y : array, shape = [n_samples]
        Class labels
    """
    if random_state is not None:
        np.random.seed(random_state)

    # Generate cluster centers
    centers = np.random.randn(n_classes, n_features) * class_sep

    # Generate samples around centers
    samples_per_class = n_samples // n_classes
    X = []
    y = []

    for i in range(n_classes):
        # Generate samples for this class
        class_samples = np.random.randn(samples_per_class, n_features) * 0.5 + centers[i]
        X.append(class_samples)
        y.extend([i] * samples_per_class)

    # Handle remainder
    remainder = n_samples - len(y)
    if remainder > 0:
        class_idx = np.random.randint(0, n_classes)
        extra_samples = np.random.randn(remainder, n_features) * 0.5 + centers[class_idx]
        X.append(extra_samples)
        y.extend([class_idx] * remainder)

    X = np.vstack(X)
    y = np.array(y)

    # Shuffle the data
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    return X, y


def generate_clustering_data(n_samples=300, n_features=2, n_clusters=3, 
                           cluster_std=1.0, random_state=None):
    """
    Generate synthetic clustering data

    Parameters:
    -----------
    n_samples : int, default=300
        Number of samples
    n_features : int, default=2
        Number of features
    n_clusters : int, default=3
        Number of clusters
    cluster_std : float, default=1.0
        Standard deviation within clusters
    random_state : int, default=None
        Random seed

    Returns:
    --------
    X : array, shape = [n_samples, n_features]
        Feature matrix
    y : array, shape = [n_samples]
        True cluster labels
    centers : array, shape = [n_clusters, n_features]
        Cluster centers
    """
    if random_state is not None:
        np.random.seed(random_state)

    # Generate cluster centers
    centers = np.random.randn(n_clusters, n_features) * 3

    # Generate samples around centers
    samples_per_cluster = n_samples // n_clusters
    X = []
    y = []

    for i in range(n_clusters):
        cluster_samples = np.random.randn(samples_per_cluster, n_features) * cluster_std + centers[i]
        X.append(cluster_samples)
        y.extend([i] * samples_per_cluster)

    # Handle remainder
    remainder = n_samples - len(y)
    if remainder > 0:
        cluster_idx = np.random.randint(0, n_clusters)
        extra_samples = np.random.randn(remainder, n_features) * cluster_std + centers[cluster_idx]
        X.append(extra_samples)
        y.extend([cluster_idx] * remainder)

    X = np.vstack(X)
    y = np.array(y)

    # Shuffle the data
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    return X, y, centers


def generate_sequence_data(seq_length=10, n_sequences=100, pattern='sine', noise=0.1, random_state=None):
    """
    Generate synthetic sequence data for RNN training

    Parameters:
    -----------
    seq_length : int, default=10
        Length of each sequence
    n_sequences : int, default=100
        Number of sequences
    pattern : str, default='sine'
        Type of pattern ('sine', 'linear', 'polynomial')
    noise : float, default=0.1
        Amount of noise to add
    random_state : int, default=None
        Random seed

    Returns:
    --------
    X : array, shape = [n_sequences, seq_length, 1]
        Input sequences
    y : array, shape = [n_sequences, seq_length, 1]
        Target sequences (next step prediction)
    """
    if random_state is not None:
        np.random.seed(random_state)

    X = []
    y = []

    for _ in range(n_sequences):
        if pattern == 'sine':
            # Generate sine wave with random phase and frequency
            phase = np.random.rand() * 2 * np.pi
            freq = 0.1 + np.random.rand() * 0.3
            t = np.linspace(0, 2*np.pi, seq_length + 1)
            sequence = np.sin(freq * t + phase)

        elif pattern == 'linear':
            # Generate linear sequence with random slope
            slope = np.random.randn() * 0.1
            intercept = np.random.randn()
            t = np.arange(seq_length + 1)
            sequence = slope * t + intercept

        elif pattern == 'polynomial':
            # Generate polynomial sequence
            coeffs = np.random.randn(3) * 0.01  # Keep coefficients small
            t = np.linspace(-1, 1, seq_length + 1)
            sequence = coeffs[0] * t**2 + coeffs[1] * t + coeffs[2]

        else:
            raise ValueError(f"Unknown pattern: {pattern}")

        # Add noise
        sequence += np.random.randn(seq_length + 1) * noise

        # Create input/target pairs
        X.append(sequence[:-1].reshape(-1, 1))
        y.append(sequence[1:].reshape(-1, 1))

    return np.array(X), np.array(y)


def load_iris_like_data(n_samples=150, random_state=None):
    """
    Generate Iris-like classification data

    Parameters:
    -----------
    n_samples : int, default=150
        Number of samples
    random_state : int, default=None
        Random seed

    Returns:
    --------
    X : array, shape = [n_samples, 4]
        Feature matrix (4 features like Iris)
    y : array, shape = [n_samples]
        Class labels (3 classes)
    feature_names : list
        Names of features
    target_names : list
        Names of classes
    """
    X, y, _ = generate_clustering_data(n_samples=n_samples, n_features=4, 
                                     n_clusters=3, cluster_std=0.5, 
                                     random_state=random_state)

    # Scale features to be more realistic
    X[:, 0] = (X[:, 0] - X[:, 0].min()) * 3 + 4  # Sepal length: 4-7
    X[:, 1] = (X[:, 1] - X[:, 1].min()) * 2 + 2  # Sepal width: 2-4
    X[:, 2] = (X[:, 2] - X[:, 2].min()) * 4 + 1  # Petal length: 1-5
    X[:, 3] = (X[:, 3] - X[:, 3].min()) * 2 + 0.1  # Petal width: 0.1-2.1

    feature_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    target_names = ['setosa', 'versicolor', 'virginica']

    return X, y, feature_names, target_names


def save_dataset(X, y, filename, feature_names=None):
    """
    Save dataset to CSV file

    Parameters:
    -----------
    X : array
        Feature matrix
    y : array
        Target values
    filename : str
        Output filename
    feature_names : list, default=None
        Names of features
    """
    if feature_names is None:
        feature_names = [f'feature_{i}' for i in range(X.shape[1])]

    # Combine features and target
    data = np.column_stack([X, y])
    header = feature_names + ['target']

    # Save to CSV
    np.savetxt(filename, data, delimiter=',', header=','.join(header), 
               comments='', fmt='%.6f')

    print(f"Dataset saved to {filename}")


def create_sample_datasets():
    """Create and save sample datasets for testing"""
    print("Creating sample datasets...")

    # Linear regression dataset
    X_lin, y_lin = generate_linear_data(n_samples=200, n_features=3, random_state=42)
    save_dataset(X_lin, y_lin, 'linear_regression_data.csv', 
                ['feature_1', 'feature_2', 'feature_3'])

    # Classification dataset
    X_cls, y_cls = generate_classification_data(n_samples=300, n_features=4, 
                                              n_classes=3, random_state=42)
    save_dataset(X_cls, y_cls, 'classification_data.csv',
                ['feature_1', 'feature_2', 'feature_3', 'feature_4'])

    # Clustering dataset
    X_cluster, y_cluster, centers = generate_clustering_data(n_samples=200, n_features=2, 
                                                           n_clusters=4, random_state=42)
    save_dataset(X_cluster, y_cluster, 'clustering_data.csv',
                ['x_coordinate', 'y_coordinate'])

    # Iris-like dataset
    X_iris, y_iris, feature_names, target_names = load_iris_like_data(random_state=42)
    save_dataset(X_iris, y_iris, 'iris_like_data.csv', feature_names)

    print("Sample datasets created successfully!")


if __name__ == "__main__":
    print("Data Loading Utilities")
    print("=" * 30)

    # Create sample datasets
    create_sample_datasets()

    # Show MNIST download instructions
    print("\nMNIST Dataset Instructions:")
    download_mnist()

    # Demonstrate data generation
    print("\nGenerating sample data...")

    X_lin, y_lin = generate_linear_data(n_samples=50, random_state=42)
    print(f"Linear data: X shape {X_lin.shape}, y shape {y_lin.shape}")

    X_cls, y_cls = generate_classification_data(n_samples=100, random_state=42)
    print(f"Classification data: X shape {X_cls.shape}, y shape {y_cls.shape}")

    X_seq, y_seq = generate_sequence_data(seq_length=10, n_sequences=20, random_state=42)
    print(f"Sequence data: X shape {X_seq.shape}, y shape {y_seq.shape}")

    print("\nData generation utilities ready!")
