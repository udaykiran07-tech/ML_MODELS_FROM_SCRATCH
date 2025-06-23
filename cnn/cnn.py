"""
Convolutional Neural Network implementation from scratch using only NumPy.
"""

import numpy as np
from .layers import Conv2D, MaxPool2D, Flatten, Dense


class CNN:
    """
    Convolutional Neural Network

    Parameters:
    -----------
    learning_rate : float, default=0.001
        Learning rate for optimization
    optimizer : str, default='adam'
        Optimizer to use ('sgd', 'adam', 'rmsprop')
    loss : str, default='categorical_crossentropy'
        Loss function
    """

    def __init__(self, learning_rate=0.001, optimizer='adam', loss='categorical_crossentropy'):
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.loss_function = loss

        self.layers = []
        self.loss_history = []

        # Optimizer state
        self.optimizer_state = {}

    def add(self, layer):
        """Add a layer to the network"""
        self.layers.append(layer)

    def compile(self):
        """Compile the network"""
        if self.optimizer == 'adam':
            self._initialize_adam()
        elif self.optimizer == 'rmsprop':
            self._initialize_rmsprop()

    def _initialize_adam(self):
        """Initialize Adam optimizer state"""
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.m = {}
        self.v = {}
        self.t = 0

        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'weights') and layer.weights is not None:
                self.m[f'weights_{i}'] = np.zeros_like(layer.weights)
                self.v[f'weights_{i}'] = np.zeros_like(layer.weights)
                self.m[f'biases_{i}'] = np.zeros_like(layer.biases)
                self.v[f'biases_{i}'] = np.zeros_like(layer.biases)

    def _initialize_rmsprop(self):
        """Initialize RMSprop optimizer state"""
        self.beta = 0.9
        self.epsilon = 1e-8
        self.cache = {}

        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'weights') and layer.weights is not None:
                self.cache[f'weights_{i}'] = np.zeros_like(layer.weights)
                self.cache[f'biases_{i}'] = np.zeros_like(layer.biases)

    def forward(self, X):
        """Forward pass through the network"""
        current_input = X

        for layer in self.layers:
            current_input = layer.forward(current_input)

        return current_input

    def backward(self, X, y, y_pred):
        """Backward pass through the network"""
        # Calculate initial gradient
        grad = self._loss_gradient(y, y_pred)

        # Backward pass through layers
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def _loss_gradient(self, y_true, y_pred):
        """Calculate gradient of loss function"""
        if self.loss_function == 'categorical_crossentropy':
            return (y_pred - y_true) / y_true.shape[0]
        elif self.loss_function == 'binary_crossentropy':
            return (y_pred - y_true) / (y_pred * (1 - y_pred) * y_true.shape[0])
        elif self.loss_function == 'mse':
            return 2 * (y_pred - y_true) / y_true.shape[0]
        else:
            raise ValueError(f"Unknown loss function: {self.loss_function}")

    def _calculate_loss(self, y_true, y_pred):
        """Calculate loss"""
        if self.loss_function == 'categorical_crossentropy':
            y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
            return -np.mean(np.sum(y_true * np.log(y_pred_clipped), axis=1))
        elif self.loss_function == 'binary_crossentropy':
            y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
            return -np.mean(y_true * np.log(y_pred_clipped) + (1 - y_true) * np.log(1 - y_pred_clipped))
        elif self.loss_function == 'mse':
            return np.mean((y_true - y_pred) ** 2)
        else:
            raise ValueError(f"Unknown loss function: {self.loss_function}")

    def _update_parameters(self):
        """Update parameters using the specified optimizer"""
        # Reinitialize optimizer state if needed
        if self.optimizer == 'adam' and not hasattr(self, 'm'):
            self._initialize_adam()
        elif self.optimizer == 'rmsprop' and not hasattr(self, 'cache'):
            self._initialize_rmsprop()

        if self.optimizer == 'sgd':
            self._sgd_update()
        elif self.optimizer == 'adam':
            self._adam_update()
        elif self.optimizer == 'rmsprop':
            self._rmsprop_update()

    def _sgd_update(self):
        """SGD parameter update"""
        for layer in self.layers:
            if hasattr(layer, 'weights') and hasattr(layer, 'grad_weights'):
                layer.weights -= self.learning_rate * layer.grad_weights
                layer.biases -= self.learning_rate * layer.grad_biases

    def _adam_update(self):
        """Adam parameter update"""
        self.t += 1

        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'weights') and hasattr(layer, 'grad_weights'):
                # Initialize if not present
                if f'weights_{i}' not in self.m:
                    self.m[f'weights_{i}'] = np.zeros_like(layer.weights)
                    self.v[f'weights_{i}'] = np.zeros_like(layer.weights)
                    self.m[f'biases_{i}'] = np.zeros_like(layer.biases)
                    self.v[f'biases_{i}'] = np.zeros_like(layer.biases)

                # Update moments
                self.m[f'weights_{i}'] = self.beta1 * self.m[f'weights_{i}'] + (1 - self.beta1) * layer.grad_weights
                self.m[f'biases_{i}'] = self.beta1 * self.m[f'biases_{i}'] + (1 - self.beta1) * layer.grad_biases

                self.v[f'weights_{i}'] = self.beta2 * self.v[f'weights_{i}'] + (1 - self.beta2) * (layer.grad_weights ** 2)
                self.v[f'biases_{i}'] = self.beta2 * self.v[f'biases_{i}'] + (1 - self.beta2) * (layer.grad_biases ** 2)

                # Bias correction
                m_hat_w = self.m[f'weights_{i}'] / (1 - self.beta1 ** self.t)
                m_hat_b = self.m[f'biases_{i}'] / (1 - self.beta1 ** self.t)
                v_hat_w = self.v[f'weights_{i}'] / (1 - self.beta2 ** self.t)
                v_hat_b = self.v[f'biases_{i}'] / (1 - self.beta2 ** self.t)

                # Update parameters
                layer.weights -= self.learning_rate * m_hat_w / (np.sqrt(v_hat_w) + self.epsilon)
                layer.biases -= self.learning_rate * m_hat_b / (np.sqrt(v_hat_b) + self.epsilon)

    def _rmsprop_update(self):
        """RMSprop parameter update"""
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'weights') and hasattr(layer, 'grad_weights'):
                # Initialize if not present
                if f'weights_{i}' not in self.cache:
                    self.cache[f'weights_{i}'] = np.zeros_like(layer.weights)
                    self.cache[f'biases_{i}'] = np.zeros_like(layer.biases)

                # Update cache
                self.cache[f'weights_{i}'] = self.beta * self.cache[f'weights_{i}'] + (1 - self.beta) * (layer.grad_weights ** 2)
                self.cache[f'biases_{i}'] = self.beta * self.cache[f'biases_{i}'] + (1 - self.beta) * (layer.grad_biases ** 2)

                # Update parameters
                layer.weights -= self.learning_rate * layer.grad_weights / (np.sqrt(self.cache[f'weights_{i}']) + self.epsilon)
                layer.biases -= self.learning_rate * layer.grad_biases / (np.sqrt(self.cache[f'biases_{i}']) + self.epsilon)

    def fit(self, X, y, epochs=100, batch_size=32, validation_data=None, verbose=True):
        """
        Train the CNN

        Parameters:
        -----------
        X : array-like, shape = [n_samples, height, width, channels]
            Training data
        y : array-like, shape = [n_samples, n_classes]
            Target values
        epochs : int, default=100
            Number of training epochs
        batch_size : int, default=32
            Batch size for training
        validation_data : tuple, default=None
            (X_val, y_val) for validation
        verbose : bool, default=True
            Whether to print training progress
        """
        self.compile()
        n_samples = X.shape[0]

        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            epoch_loss = 0
            n_batches = 0

            # Mini-batch training
            for i in range(0, n_samples, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]

                # Forward pass
                y_pred = self.forward(X_batch)

                # Calculate loss
                batch_loss = self._calculate_loss(y_batch, y_pred)
                epoch_loss += batch_loss
                n_batches += 1

                # Backward pass
                self.backward(X_batch, y_batch, y_pred)

                # Update parameters
                self._update_parameters()

            # Average loss for epoch
            avg_loss = epoch_loss / n_batches
            self.loss_history.append(avg_loss)

            # Validation
            val_loss = None
            val_accuracy = None
            if validation_data is not None:
                X_val, y_val = validation_data
                y_val_pred = self.predict(X_val)
                val_loss = self._calculate_loss(y_val, y_val_pred)
                val_accuracy = self._calculate_accuracy(y_val, y_val_pred)

            # Print progress
            if verbose and (epoch + 1) % 10 == 0:
                if val_loss is not None:
                    print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_accuracy:.4f}")
                else:
                    print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")

    def predict(self, X):
        """Make predictions"""
        return self.forward(X)

    def _calculate_accuracy(self, y_true, y_pred):
        """Calculate accuracy"""
        y_true_classes = np.argmax(y_true, axis=1)
        y_pred_classes = np.argmax(y_pred, axis=1)
        return np.mean(y_true_classes == y_pred_classes)

    def evaluate(self, X, y):
        """Evaluate the model"""
        y_pred = self.predict(X)
        loss = self._calculate_loss(y, y_pred)
        accuracy = self._calculate_accuracy(y, y_pred)
        return loss, accuracy


def create_simple_cnn(input_shape, num_classes):
    """
    Create a simple CNN architecture

    Parameters:
    -----------
    input_shape : tuple
        Shape of input data (height, width, channels)
    num_classes : int
        Number of output classes

    Returns:
    --------
    model : CNN
        Compiled CNN model
    """
    model = CNN(learning_rate=0.001, optimizer='adam', loss='categorical_crossentropy')

    # Convolutional layers
    model.add(Conv2D(filters=32, kernel_size=3, activation='relu'))
    model.add(MaxPool2D(pool_size=2))
    model.add(Conv2D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPool2D(pool_size=2))

    # Flatten and dense layers
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))

    return model


if __name__ == "__main__":
    # Example usage
    print("CNN Implementation Example:")

    # Create synthetic image data
    np.random.seed(42)
    n_samples = 1000
    height, width, channels = 28, 28, 1
    num_classes = 10

    # Generate synthetic data
    X = np.random.rand(n_samples, height, width, channels)
    y = np.random.randint(0, num_classes, n_samples)

    # Convert labels to one-hot
    y_onehot = np.eye(num_classes)[y]

    # Split data
    split_idx = int(0.8 * n_samples)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y_onehot[:split_idx], y_onehot[split_idx:]

    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")

    # Create and train model
    model = create_simple_cnn((height, width, channels), num_classes)

    print("\nTraining CNN...")
    model.fit(X_train, y_train, epochs=20, batch_size=32, 
              validation_data=(X_test, y_test), verbose=True)

    # Evaluate model
    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print(f"\nTest Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    print("\nCNN training completed successfully!")
