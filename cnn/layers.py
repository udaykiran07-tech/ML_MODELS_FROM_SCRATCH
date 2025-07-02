"""
Convolutional Neural Network layers implementation from scratch using only NumPy.
"""

import numpy as np


class Conv2D:
    """
    2D Convolutional layer

    Parameters:
    -----------
    filters : int
        Number of output filters
    kernel_size : int or tuple
        Size of the convolution kernel
    stride : int or tuple, default=1
        Stride of the convolution
    padding : str, default='valid'
        Padding type ('valid' or 'same')
    activation : str, default=None
        Activation function
    """

    def __init__(self, filters, kernel_size, stride=1, padding='valid', activation=None):
        self.filters = filters
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding
        self.activation = activation

        # Initialize weights and biases
        self.weights = None
        self.biases = None

        # Store inputs and outputs for backpropagation
        self.inputs = None
        self.outputs = None

        # Gradients
        self.grad_weights = None
        self.grad_biases = None

    def initialize_weights(self, input_channels):
        """Initialize weights using He initialization"""
        fan_in = input_channels * self.kernel_size[0] * self.kernel_size[1]
        std = np.sqrt(2.0 / fan_in)

        self.weights = np.random.normal(0, std, 
                                       (self.filters, input_channels, 
                                        self.kernel_size[0], self.kernel_size[1]))
        self.biases = np.zeros((self.filters,))

    def forward(self, inputs):
        """Forward pass through convolutional layer"""
        self.inputs = inputs
        batch_size, input_height, input_width, input_channels = inputs.shape

        if self.weights is None:
            self.initialize_weights(input_channels)

        # Calculate output dimensions
        if self.padding == 'same':
            pad_h = ((input_height - 1) * self.stride[0] + self.kernel_size[0] - input_height) // 2
            pad_w = ((input_width - 1) * self.stride[1] + self.kernel_size[1] - input_width) // 2
            output_height = input_height
            output_width = input_width
        else:  # 'valid'
            pad_h = pad_w = 0
            output_height = (input_height - self.kernel_size[0]) // self.stride[0] + 1
            output_width = (input_width - self.kernel_size[1]) // self.stride[1] + 1

        # Pad input if necessary
        if pad_h > 0 or pad_w > 0:
            padded_input = np.pad(inputs, ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)), 
                                 mode='constant', constant_values=0)
        else:
            padded_input = inputs

        # Initialize output
        output = np.zeros((batch_size, output_height, output_width, self.filters))

        # Perform convolution
        for b in range(batch_size):
            for f in range(self.filters):
                for i in range(0, output_height * self.stride[0], self.stride[0]):
                    for j in range(0, output_width * self.stride[1], self.stride[1]):
                        # Extract patch
                        patch = padded_input[b, i:i+self.kernel_size[0], j:j+self.kernel_size[1], :]
                        # Compute convolution
                        output[b, i//self.stride[0], j//self.stride[1], f] = \
                            np.sum(patch * self.weights[f]) + self.biases[f]

        # Apply activation if specified
        if self.activation:
            output = self._apply_activation(output)

        self.outputs = output
        return output

    def backward(self, grad_output):
        """Backward pass through convolutional layer"""
        batch_size, input_height, input_width, input_channels = self.inputs.shape
        _, output_height, output_width, _ = grad_output.shape

        # Apply activation derivative if needed
        if self.activation:
            grad_output = grad_output * self._activation_derivative(self.outputs)

        # Initialize gradients
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_biases = np.zeros_like(self.biases)
        grad_input = np.zeros_like(self.inputs)

        # Calculate padding
        if self.padding == 'same':
            pad_h = ((input_height - 1) * self.stride[0] + self.kernel_size[0] - input_height) // 2
            pad_w = ((input_width - 1) * self.stride[1] + self.kernel_size[1] - input_width) // 2
        else:
            pad_h = pad_w = 0

        # Pad input
        if pad_h > 0 or pad_w > 0:
            padded_input = np.pad(self.inputs, ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)), 
                                 mode='constant', constant_values=0)
            padded_grad_input = np.zeros_like(padded_input)
        else:
            padded_input = self.inputs
            padded_grad_input = grad_input

        # Compute gradients
        for b in range(batch_size):
            for f in range(self.filters):
                for i in range(0, output_height * self.stride[0], self.stride[0]):
                    for j in range(0, output_width * self.stride[1], self.stride[1]):
                        # Gradient w.r.t. bias
                        self.grad_biases[f] += grad_output[b, i//self.stride[0], j//self.stride[1], f]

                        # Extract patch
                        patch = padded_input[b, i:i+self.kernel_size[0], j:j+self.kernel_size[1], :]

                        # Gradient w.r.t. weights
                        self.grad_weights[f] += patch * grad_output[b, i//self.stride[0], j//self.stride[1], f]

                        # Gradient w.r.t. input
                        padded_grad_input[b, i:i+self.kernel_size[0], j:j+self.kernel_size[1], :] += \
                            self.weights[f] * grad_output[b, i//self.stride[0], j//self.stride[1], f]

        # Remove padding from gradient
        if pad_h > 0 or pad_w > 0:
            grad_input = padded_grad_input[:, pad_h:-pad_h, pad_w:-pad_w, :]
        else:
            grad_input = padded_grad_input

        # Average gradients over batch
        self.grad_weights /= batch_size
        self.grad_biases /= batch_size

        return grad_input

    def _apply_activation(self, x):
        """Apply activation function"""
        if self.activation == 'relu':
            return np.maximum(0, x)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        elif self.activation == 'tanh':
            return np.tanh(x)
        else:
            raise ValueError(f"Unknown activation function: {self.activation}")

    def _activation_derivative(self, x):
        """Calculate activation function derivative"""
        if self.activation == 'relu':
            return (x > 0).astype(float)
        elif self.activation == 'sigmoid':
            return x * (1 - x)
        elif self.activation == 'tanh':
            return 1 - x**2
        else:
            raise ValueError(f"Unknown activation function: {self.activation}")


class MaxPool2D:
    """
    2D Max Pooling layer

    Parameters:
    -----------
    pool_size : int or tuple, default=2
        Size of the pooling window
    stride : int or tuple, default=None
        Stride of the pooling (defaults to pool_size)
    """

    def __init__(self, pool_size=2, stride=None):
        self.pool_size = pool_size if isinstance(pool_size, tuple) else (pool_size, pool_size)
        self.stride = stride if stride is not None else self.pool_size
        self.stride = self.stride if isinstance(self.stride, tuple) else (self.stride, self.stride)

        # Store for backpropagation
        self.inputs = None
        self.mask = None

    def forward(self, inputs):
        """Forward pass through max pooling layer"""
        self.inputs = inputs
        batch_size, input_height, input_width, channels = inputs.shape

        # Calculate output dimensions
        output_height = (input_height - self.pool_size[0]) // self.stride[0] + 1
        output_width = (input_width - self.pool_size[1]) // self.stride[1] + 1

        # Initialize output and mask
        output = np.zeros((batch_size, output_height, output_width, channels))
        self.mask = np.zeros_like(inputs)

        # Perform max pooling
        for b in range(batch_size):
            for c in range(channels):
                for i in range(0, output_height * self.stride[0], self.stride[0]):
                    for j in range(0, output_width * self.stride[1], self.stride[1]):
                        # Extract patch
                        patch = inputs[b, i:i+self.pool_size[0], j:j+self.pool_size[1], c]

                        # Find max value and its position
                        max_val = np.max(patch)
                        max_pos = np.unravel_index(np.argmax(patch), patch.shape)

                        # Store max value in output
                        output[b, i//self.stride[0], j//self.stride[1], c] = max_val

                        # Create mask for backpropagation
                        self.mask[b, i+max_pos[0], j+max_pos[1], c] = 1

        return output

    def backward(self, grad_output):
        """Backward pass through max pooling layer"""
        batch_size, output_height, output_width, channels = grad_output.shape
        grad_input = np.zeros_like(self.inputs)

        # Distribute gradients back to max positions
        for b in range(batch_size):
            for c in range(channels):
                for i in range(0, output_height * self.stride[0], self.stride[0]):
                    for j in range(0, output_width * self.stride[1], self.stride[1]):
                        # Get gradient for this pooling window
                        grad_val = grad_output[b, i//self.stride[0], j//self.stride[1], c]

                        # Distribute to the max position
                        patch_mask = self.mask[b, i:i+self.pool_size[0], j:j+self.pool_size[1], c]
                        grad_input[b, i:i+self.pool_size[0], j:j+self.pool_size[1], c] += \
                            patch_mask * grad_val

        return grad_input


class Flatten:
    """
    Flatten layer to convert from 4D to 2D for dense layers
    """

    def __init__(self):
        self.input_shape = None

    def forward(self, inputs):
        """Forward pass through flatten layer"""
        self.input_shape = inputs.shape
        batch_size = inputs.shape[0]
        return inputs.reshape(batch_size, -1)

    def backward(self, grad_output):
        """Backward pass through flatten layer"""
        return grad_output.reshape(self.input_shape)


class Dense:
    """
    Fully connected layer for CNN
    """

    def __init__(self, units, activation=None):
        self.units = units
        self.activation = activation

        # Parameters
        self.weights = None
        self.biases = None

        # Store for backpropagation
        self.inputs = None
        self.outputs = None

        # Gradients
        self.grad_weights = None
        self.grad_biases = None

    def initialize_weights(self, input_dim):
        """Initialize weights"""
        limit = np.sqrt(6.0 / (input_dim + self.units))
        self.weights = np.random.uniform(-limit, limit, (input_dim, self.units))
        self.biases = np.zeros((1, self.units))

    def forward(self, inputs):
        """Forward pass"""
        if self.weights is None:
            self.initialize_weights(inputs.shape[1])

        self.inputs = inputs
        linear_output = np.dot(inputs, self.weights) + self.biases

        if self.activation:
            self.outputs = self._apply_activation(linear_output)
        else:
            self.outputs = linear_output

        return self.outputs

    def backward(self, grad_output):
        """Backward pass"""
        if self.activation:
            grad_output = grad_output * self._activation_derivative(self.outputs)

        self.grad_weights = np.dot(self.inputs.T, grad_output) / self.inputs.shape[0]
        self.grad_biases = np.mean(grad_output, axis=0, keepdims=True)

        grad_inputs = np.dot(grad_output, self.weights.T)
        return grad_inputs

    def _apply_activation(self, x):
        """Apply activation function"""
        if self.activation == 'relu':
            return np.maximum(0, x)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        elif self.activation == 'tanh':
            return np.tanh(x)
        elif self.activation == 'softmax':
            exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
            return exp_x / np.sum(exp_x, axis=1, keepdims=True)
        else:
            raise ValueError(f"Unknown activation function: {self.activation}")

    def _activation_derivative(self, x):
        """Calculate activation function derivative"""
        if self.activation == 'relu':
            return (x > 0).astype(float)
        elif self.activation == 'sigmoid':
            return x * (1 - x)
        elif self.activation == 'tanh':
            return 1 - x**2
        elif self.activation == 'softmax':
            return np.ones_like(x)
        else:
            raise ValueError(f"Unknown activation function: {self.activation}")


if __name__ == "__main__":
    # Test CNN layers
    print("Testing CNN Layers:")

    # Test Conv2D layer
    print("\n1. Testing Conv2D Layer:")
    conv = Conv2D(filters=32, kernel_size=3, activation='relu')

    # Create sample input (batch_size=2, height=28, width=28, channels=1)
    X = np.random.randn(2, 28, 28, 1)

    # Forward pass
    output = conv.forward(X)
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Weights shape: {conv.weights.shape}")

    # Backward pass
    grad_output = np.random.randn(*output.shape)
    grad_input = conv.backward(grad_output)
    print(f"Gradient input shape: {grad_input.shape}")

    # Test MaxPool2D layer
    print("\n2. Testing MaxPool2D Layer:")
    maxpool = MaxPool2D(pool_size=2, stride=2)

    # Forward pass
    pool_output = maxpool.forward(output)
    print(f"Before pooling: {output.shape}")
    print(f"After pooling: {pool_output.shape}")

    # Backward pass
    grad_pool = np.random.randn(*pool_output.shape)
    grad_pool_input = maxpool.backward(grad_pool)
    print(f"Pooling gradient shape: {grad_pool_input.shape}")

    # Test Flatten layer
    print("\n3. Testing Flatten Layer:")
    flatten = Flatten()

    # Forward pass
    flat_output = flatten.forward(pool_output)
    print(f"Before flatten: {pool_output.shape}")
    print(f"After flatten: {flat_output.shape}")

    # Backward pass
    grad_flat = np.random.randn(*flat_output.shape)
    grad_flat_input = flatten.backward(grad_flat)
    print(f"Flatten gradient shape: {grad_flat_input.shape}")

    # Test Dense layer
    print("\n4. Testing Dense Layer:")
    dense = Dense(units=10, activation='softmax')

    # Forward pass
    dense_output = dense.forward(flat_output)
    print(f"Dense input shape: {flat_output.shape}")
    print(f"Dense output shape: {dense_output.shape}")
    print(f"Dense weights shape: {dense.weights.shape}")

    print("\nAll CNN layers tested successfully!")
