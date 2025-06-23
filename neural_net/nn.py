"""
Neural Network implementation from scratch using only NumPy.
"""

import numpy as np
from .layers import Dense, Dropout, BatchNormalization, Activation


class NeuralNetwork:
    """
    Multi-layer Neural Network

    Parameters:
    -----------
    learning_rate : float, default=0.001
        Learning rate for optimization
    optimizer : str, default='adam'
        Optimizer to use ('sgd', 'adam', 'rmsprop')
    loss : str, default='mse'
        Loss function ('mse', 'categorical_crossentropy', 'binary_crossentropy')
    """

    def __init__(self, learning_rate=0.001, optimizer='adam', loss='mse'):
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
        """Compile the network (initialize optimizer state)"""
        if self.optimizer == 'adam':
            self._initialize_adam()
        elif self.optimizer == 'rmsprop':
            self._initialize_rmsprop()

    def _initialize_adam(self):
        """Initialize Adam optimizer state"""
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.m = {}  # First moment
        self.v = {}  # Second moment
        self.t = 0   # Time step

        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'weights'):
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
            if hasattr(layer, 'weights'):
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
        # Calculate initial gradient based on loss function
        grad = self._loss_gradient(y, y_pred)

        # Backward pass through layers
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def _loss_gradient(self, y_true, y_pred):
        """Calculate gradient of loss function"""
        if self.loss_function == 'mse':
            return 2 * (y_pred - y_true) / y_true.shape[0]
        elif self.loss_function == 'categorical_crossentropy':
            return (y_pred - y_true) / y_true.shape[0]
        elif self.loss_function == 'binary_crossentropy':
            return (y_pred - y_true) / (y_pred * (1 - y_pred) * y_true.shape[0])
        else:
            raise ValueError(f"Unknown loss function: {self.loss_function}")

    def _calculate_loss(self, y_true, y_pred):
        """Calculate loss"""
        if self.loss_function == 'mse':
            return np.mean((y_true - y_pred) ** 2)
        elif self.loss_function == 'categorical_crossentropy':
            # Avoid log(0)
            y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
            return -np.mean(np.sum(y_true * np.log(y_pred_clipped), axis=1))
        elif self.loss_function == 'binary_crossentropy':
            # Avoid log(0)
            y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
            return -np.mean(y_true * np.log(y_pred_clipped) + (1 - y_true) * np.log(1 - y_pred_clipped))
        else:
            raise ValueError(f"Unknown loss function: {self.loss_function}")

    def _update_parameters(self):
        """Update parameters using the specified optimizer"""
        if self.optimizer == 'sgd':
            self._sgd_update()
        elif self.optimizer == 'adam':
            self._adam_update()
        elif self.optimizer == 'rmsprop':
            self._rmsprop_update()
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")

    def _sgd_update(self):
        """SGD parameter update"""
        for layer in self.layers:
            if hasattr(layer, 'weights'):
                layer.weights -= self.learning_rate * layer.grad_weights
                layer.biases -= self.learning_rate * layer.grad_biases

    def _adam_update(self):
        """Adam parameter update"""
        self.t += 1

        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'weights'):
                # Update biased first moment estimate
                self.m[f'weights_{i}'] = self.beta1 * self.m[f'weights_{i}'] + (1 - self.beta1) * layer.grad_weights
                self.m[f'biases_{i}'] = self.beta1 * self.m[f'biases_{i}'] + (1 - self.beta1) * layer.grad_biases

                # Update biased second moment estimate
                self.v[f'weights_{i}'] = self.beta2 * self.v[f'weights_{i}'] + (1 - self.beta2) * (layer.grad_weights ** 2)
                self.v[f'biases_{i}'] = self.beta2 * self.v[f'biases_{i}'] + (1 - self.beta2) * (layer.grad_biases ** 2)

                # Compute bias-corrected moment estimates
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
            if hasattr(layer, 'weights'):
                # Update cache
                self.cache[f'weights_{i}'] = self.beta * self.cache[f'weights_{i}'] + (1 - self.beta) * (layer.grad_weights ** 2)
                self.cache[f'biases_{i}'] = self.beta * self.cache[f'biases_{i}'] + (1 - self.beta) * (layer.grad_biases ** 2)

                # Update parameters
                layer.weights -= self.learning_rate * layer.grad_weights / (np.sqrt(self.cache[f'weights_{i}']) + self.epsilon)
                layer.biases -= self.learning_rate * layer.grad_biases / (np.sqrt(self.cache[f'biases_{i}']) + self.epsilon)

    def _set_training_mode(self, training):
        """Set training mode for all layers"""
        for layer in self.layers:
            if hasattr(layer, 'set_training'):
                layer.set_training(training)

    def fit(self, X, y, epochs=100, batch_size=32, validation_data=None, verbose=True):
        """
        Train the neural network

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Training data
        y : array-like, shape = [n_samples, n_outputs]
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
            # Set training mode
            self._set_training_mode(True)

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
            if validation_data is not None:
                self._set_training_mode(False)
                X_val, y_val = validation_data
                y_val_pred = self.forward(X_val)
                val_loss = self._calculate_loss(y_val, y_val_pred)

            # Print progress
            if verbose and (epoch + 1) % 10 == 0:
                if val_loss is not None:
                    print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f} - Val Loss: {val_loss:.4f}")
                else:
                    print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")

    def predict(self, X):
        """Make predictions"""
        self._set_training_mode(False)
        return self.forward(X)

    def evaluate(self, X, y):
        """Evaluate the model"""
        self._set_training_mode(False)
        y_pred = self.forward(X)
        loss = self._calculate_loss(y, y_pred)

        # Calculate accuracy for classification
        if self.loss_function in ['categorical_crossentropy', 'binary_crossentropy']:
            if y.shape[1] > 1:  # Multi-class
                accuracy = np.mean(np.argmax(y, axis=1) == np.argmax(y_pred, axis=1))
            else:  # Binary
                accuracy = np.mean((y_pred > 0.5) == y)
            return loss, accuracy
        else:
            return loss


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_classification, make_regression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    print("Neural Network Example:")

    # Classification example
    print("\n1. Classification Example:")
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=3, 
                              n_informative=10, random_state=42)

    # Preprocess data
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # One-hot encode labels
    y_onehot = np.eye(3)[y]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)

    # Create model
    model = NeuralNetwork(learning_rate=0.001, optimizer='adam', loss='categorical_crossentropy')
    model.add(Dense(64, activation='relu', input_dim=20))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(3, activation='softmax'))

    # Train model
    model.fit(X_train, y_train, epochs=100, batch_size=32, 
              validation_data=(X_test, y_test), verbose=True)

    # Evaluate
    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

    # Regression example
    print("\n2. Regression Example:")
    X_reg, y_reg = make_regression(n_samples=1000, n_features=10, noise=0.1, random_state=42)

    # Preprocess
    X_reg = scaler.fit_transform(X_reg)
    y_reg = y_reg.reshape(-1, 1)

    # Split data
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42)

    # Create regression model
    model_reg = NeuralNetwork(learning_rate=0.001, optimizer='adam', loss='mse')
    model_reg.add(Dense(64, activation='relu', input_dim=10))
    model_reg.add(Dense(32, activation='relu'))
    model_reg.add(Dense(1, activation='linear'))

    # Train
    model_reg.fit(X_train_reg, y_train_reg, epochs=100, batch_size=32, verbose=False)

    # Evaluate
    test_loss_reg = model_reg.evaluate(X_test_reg, y_test_reg)
    print(f"Regression Test Loss (MSE): {test_loss_reg:.4f}")
