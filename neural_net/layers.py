import numpy as np

class Dense:
    """
    Fully connected (Dense) layer implementation.
    """
    def __init__(self, units, activation=None, input_dim=None):
        self.units = units
        self.activation = activation
        self.input_dim = input_dim
        # Initialize weights and biases
        if input_dim is not None:
            self.weights = np.random.randn(input_dim, units) * np.sqrt(2.0 / input_dim)
        else:
            self.weights = None  # Will be initialized on first forward pass
        self.biases = np.zeros((1, units))
        # Gradients
        self.grad_weights = None
        self.grad_biases = None
        self.dinputs = None

    def forward(self, inputs):
        if self.weights is None:
            self.weights = np.random.randn(inputs.shape[1], self.units) * np.sqrt(2.0 / inputs.shape[1])
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases
        if self.activation is not None and self.activation != 'linear':
            self.output = Activation(self.activation).forward(self.output)
        return self.output

    def backward(self, dvalues):
        if self.activation is not None and self.activation != 'linear':
            dvalues = Activation(self.activation).backward(dvalues)
        self.grad_weights = np.dot(self.inputs.T, dvalues)
        self.grad_biases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = np.dot(dvalues, self.weights.T)
        return self.dinputs

class Activation:
    """
    Generic activation wrapper for string-based activation selection.
    """
    def __init__(self, activation_type):
        if activation_type == 'relu':
            self.activation = Activation_ReLU()
        elif activation_type == 'sigmoid':
            self.activation = Activation_Sigmoid()
        elif activation_type == 'tanh':
            self.activation = Activation_Tanh()
        elif activation_type == 'softmax':
            self.activation = Activation_Softmax()
        elif activation_type == 'linear':
            self.activation = None
        else:
            raise ValueError(f"Unknown activation: {activation_type}")

    def forward(self, inputs):
        if self.activation:
            return self.activation.forward(inputs)
        return inputs

    def backward(self, dvalues):
        if self.activation:
            return self.activation.backward(dvalues)
        return dvalues

class Activation_ReLU:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)
        return self.output

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0
        return self.dinputs

class Activation_Sigmoid:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = 1 / (1 + np.exp(-np.clip(inputs, -250, 250)))
        return self.output

    def backward(self, dvalues):
        self.dinputs = dvalues * (1 - self.output) * self.output
        return self.dinputs

class Activation_Tanh:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.tanh(inputs)
        return self.output

    def backward(self, dvalues):
        self.dinputs = dvalues * (1 - self.output ** 2)
        return self.dinputs

class Activation_Softmax:
    def forward(self, inputs):
        self.inputs = inputs
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities
        return self.output

    def backward(self, dvalues):
        self.dinputs = np.empty_like(dvalues)
        for index, (single_output, single_dvalues) in enumerate(zip(self.output, dvalues)):
            single_output = single_output.reshape(-1, 1)
            jacobian_matrix = np.diagflat(single_output) - np.dot(single_output, single_output.T)
            self.dinputs[index] = np.dot(jacobian_matrix, single_dvalues)
        return self.dinputs

class BatchNormalization:
    """
    Batch Normalization layer.
    """
    def __init__(self, momentum=0.9, epsilon=1e-5):
        self.momentum = momentum
        self.epsilon = epsilon
        self.gamma = None
        self.beta = None
        self.running_mean = None
        self.running_var = None

    def forward(self, inputs, training=True):
        self.inputs = inputs
        if self.gamma is None:
            self.gamma = np.ones((1, inputs.shape[1]))
            self.beta = np.zeros((1, inputs.shape[1]))
            self.running_mean = np.zeros((1, inputs.shape[1]))
            self.running_var = np.ones((1, inputs.shape[1]))

        if training:
            self.mean = np.mean(inputs, axis=0, keepdims=True)
            self.var = np.var(inputs, axis=0, keepdims=True)
            self.norm = (inputs - self.mean) / np.sqrt(self.var + self.epsilon)
            self.output = self.gamma * self.norm + self.beta

            # Update running stats
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * self.var
        else:
            norm = (inputs - self.running_mean) / np.sqrt(self.running_var + self.epsilon)
            self.output = self.gamma * norm + self.beta
        return self.output

    def backward(self, dvalues):
        N, D = dvalues.shape
        X_mu = self.inputs - self.mean
        std_inv = 1. / np.sqrt(self.var + self.epsilon)

        dnorm = dvalues * self.gamma
        dvar = np.sum(dnorm * X_mu, axis=0, keepdims=True) * -0.5 * std_inv**3
        dmean = np.sum(dnorm * -std_inv, axis=0, keepdims=True) + dvar * np.mean(-2. * X_mu, axis=0, keepdims=True)

        self.dgamma = np.sum(dvalues * self.norm, axis=0, keepdims=True)
        self.dbeta = np.sum(dvalues, axis=0, keepdims=True)

        self.dinputs = (dnorm * std_inv) + (dvar * 2 * X_mu / N) + (dmean / N)
        return self.dinputs

class Dropout:
    def __init__(self, rate=0.5):
        self.rate = 1 - rate

    def forward(self, inputs, training=True):
        self.inputs = inputs
        if not training:
            self.output = inputs.copy()
            return self.output
        self.binary_mask = np.random.binomial(1, self.rate, size=inputs.shape) / self.rate
        self.output = inputs * self.binary_mask
        return self.output

    def backward(self, dvalues):
        self.dinputs = dvalues * self.binary_mask
        return self.dinputs
