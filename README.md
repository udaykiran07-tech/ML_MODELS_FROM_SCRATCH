# Machine Learning From Scratch

A comprehensive implementation of fundamental machine learning algorithms from scratch using only NumPy and basic Python libraries. This project demonstrates the mathematical foundations and inner workings of popular ML algorithms without relying on high-level libraries like scikit-learn or TensorFlow.

## 🎯 Project Structure

```
ml-from-scratch/
├── README.md
├── requirements.txt
├── models/                    # Basic ML algorithms
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── decision_tree.py
│   ├── knn.py
│   ├── kmeans.py
│   └── __init__.py
├── neural_net/               # Neural network implementations
│   ├── nn.py
│   ├── train_mnist.py
│   └── layers.py
├── cnn/                      # Convolutional neural networks
│   ├── cnn.py
│   ├── layers.py
│   └── train.py
├── rnn/                      # Recurrent neural networks
│   ├── rnn.py
│   └── char_rnn.py
├── notebooks/                # Demo notebooks
│   ├── demo_linear.ipynb
│   ├── demo_tree.ipynb
│   └── demo_nn.ipynb
├── data/                     # Datasets and download scripts
│   └── (download links or small datasets)
├── utils/                    # Utility functions
│   ├── metrics.py
│   ├── plot_utils.py
│   └── __init__.py
└── tests/                    # Unit tests
    ├── test_models.py
    └── test_utils.py
```

## 🚀 Features

### Basic Machine Learning Models
- **Linear Regression**: Gradient descent implementation
- **Logistic Regression**: Binary and multiclass classification
- **Decision Tree**: Information gain and Gini impurity
- **K-Nearest Neighbors**: Distance-based classification
- **K-Means Clustering**: Unsupervised clustering

### Neural Networks
- **Basic Neural Network**: Feedforward with backpropagation
- **Convolutional Neural Network**: Conv2D, pooling, and fully connected layers
- **Recurrent Neural Network**: Vanilla RNN and character-level modeling

### Utilities
- Performance metrics (accuracy, precision, recall, F1-score)
- Visualization tools using Matplotlib and Plotly
- Data preprocessing utilities

## 📦 Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/ml-from-scratch.git
cd ml-from-scratch
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run tests (optional):
```bash
python -m pytest tests/
```

## 🔧 Usage

### Basic Models Example
```python
from models.linear_regression import LinearRegression
import numpy as np

# Generate sample data
X = np.random.randn(100, 1)
y = 2 * X.flatten() + 1 + np.random.randn(100) * 0.1

# Create and train model
model = LinearRegression(learning_rate=0.01, n_iters=1000)
model.fit(X, y)

# Make predictions
predictions = model.predict(X)
```

### Neural Network Example
```python
from neural_net.nn import NeuralNetwork
from neural_net.layers import Dense
import numpy as np

# Create network architecture
model = NeuralNetwork()
model.add(Dense(128, activation='relu', input_dim=784))
model.add(Dense(64, activation='relu'))
model.add(Dense(10, activation='softmax'))

# Train the model
model.fit(X_train, y_train, epochs=100, batch_size=32)
```

## 📊 Algorithms Implemented

| Algorithm | Type | Features |
|-----------|------|----------|
| Linear Regression | Supervised | Gradient descent, MSE loss |
| Logistic Regression | Supervised | Sigmoid activation, cross-entropy loss |
| Decision Tree | Supervised | Information gain, pruning |
| K-NN | Supervised | Euclidean distance, majority voting |
| K-Means | Unsupervised | Lloyd's algorithm, centroid updates |
| Neural Network | Supervised | Backpropagation, multiple layers |
| CNN | Supervised | Convolution, pooling, feature maps |
| RNN | Supervised | Sequence modeling, hidden states |

## 🧪 Examples and Demos

The `notebooks/` directory contains interactive Jupyter notebooks demonstrating:
- Algorithm comparisons with scikit-learn
- Visualization of decision boundaries
- Training progress and loss curves
- Performance metrics analysis

## 🤝 Contributing

Contributions are welcome! Please follow these steps:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📈 Learning Objectives

This project helps you understand:
- Mathematical foundations of ML algorithms
- Implementation details often hidden in libraries
- Gradient computation and optimization
- Neural network architectures from first principles
- Trade-offs between different approaches

## 📝 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- Inspired by various educational resources and papers
- Built for educational purposes and deeper ML understanding
- Based on mathematical foundations from classic ML textbooks

---

**Note**: These implementations prioritize clarity and educational value over computational efficiency. For production use, consider optimized libraries like scikit-learn, PyTorch, or TensorFlow.
