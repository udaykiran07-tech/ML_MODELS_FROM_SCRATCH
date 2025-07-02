"""
Recurrent Neural Network implementation from scratch using only NumPy.
"""

import numpy as np


class SimpleRNN:
    """
    Simple Recurrent Neural Network (Vanilla RNN)

    Parameters:
    -----------
    hidden_size : int
        Number of hidden units
    input_size : int
        Size of input features
    output_size : int
        Size of output
    learning_rate : float, default=0.001
        Learning rate for training
    seq_length : int, default=None
        Sequence length for truncated BPTT
    """

    def __init__(self, hidden_size, input_size, output_size, learning_rate=0.001, seq_length=None):
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.seq_length = seq_length

        # Initialize weights
        self._initialize_weights()

        # Training history
        self.loss_history = []

    def _initialize_weights(self):
        """Initialize weights using Xavier initialization"""
        # Input to hidden weights
        self.Wxh = np.random.randn(self.hidden_size, self.input_size) * 0.01

        # Hidden to hidden weights
        self.Whh = np.random.randn(self.hidden_size, self.hidden_size) * 0.01

        # Hidden to output weights
        self.Why = np.random.randn(self.output_size, self.hidden_size) * 0.01

        # Biases
        self.bh = np.zeros((self.hidden_size, 1))
        self.by = np.zeros((self.output_size, 1))

    def forward(self, inputs, h_prev=None):
        """
        Forward pass through RNN

        Parameters:
        -----------
        inputs : array-like, shape = [seq_length, input_size] or [seq_length, batch_size, input_size]
        h_prev : array-like, shape = [hidden_size, 1] or [hidden_size, batch_size]
            Previous hidden state

        Returns:
        --------
        outputs : list of arrays
            Output at each time step
        hidden_states : list of arrays
            Hidden states at each time step
        """
        # Handle different input shapes
        if len(inputs.shape) == 2:
            inputs = inputs.reshape(inputs.shape[0], inputs.shape[1], 1)

        seq_length, input_size, batch_size = inputs.shape

        if h_prev is None:
            h_prev = np.zeros((self.hidden_size, batch_size))

        # Store states for backpropagation
        hidden_states = []
        outputs = []

        h = h_prev.copy()

        for t in range(seq_length):
            # Current input
            x = inputs[t].reshape(input_size, batch_size)

            # Hidden state update
            h = np.tanh(np.dot(self.Wxh, x) + np.dot(self.Whh, h) + self.bh)

            # Output
            y = np.dot(self.Why, h) + self.by

            hidden_states.append(h.copy())
            outputs.append(y.copy())

        return outputs, hidden_states

    def backward(self, inputs, targets, outputs, hidden_states):
        """
        Backward pass through RNN using BPTT

        Parameters:
        -----------
        inputs : array-like
            Input sequences
        targets : array-like
            Target sequences
        outputs : list
            Outputs from forward pass
        hidden_states : list
            Hidden states from forward pass
        """
        # Handle input shapes
        if len(inputs.shape) == 2:
            inputs = inputs.reshape(inputs.shape[0], inputs.shape[1], 1)
        if len(targets.shape) == 2:
            targets = targets.reshape(targets.shape[0], targets.shape[1], 1)

        seq_length, input_size, batch_size = inputs.shape

        # Initialize gradients
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)

        dh_next = np.zeros((self.hidden_size, batch_size))

        # Backward pass through time
        for t in reversed(range(seq_length)):
            # Output error
            dy = outputs[t] - targets[t]

            # Output layer gradients
            dWhy += np.dot(dy, hidden_states[t].T)
            dby += np.sum(dy, axis=1, keepdims=True)

            # Hidden state error
            dh = np.dot(self.Why.T, dy) + dh_next

            # Hidden layer gradients (through tanh)
            dh_raw = (1 - hidden_states[t] ** 2) * dh

            # Input gradients
            x = inputs[t].reshape(input_size, batch_size)
            dWxh += np.dot(dh_raw, x.T)

            # Hidden-to-hidden gradients
            if t > 0:
                dWhh += np.dot(dh_raw, hidden_states[t-1].T)

            # Bias gradients
            dbh += np.sum(dh_raw, axis=1, keepdims=True)

            # Pass error to previous time step
            dh_next = np.dot(self.Whh.T, dh_raw)

        # Clip gradients to prevent exploding gradients
        for grad in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(grad, -5, 5, out=grad)

        # Update weights
        self.Wxh -= self.learning_rate * dWxh
        self.Whh -= self.learning_rate * dWhh
        self.Why -= self.learning_rate * dWhy
        self.bh -= self.learning_rate * dbh
        self.by -= self.learning_rate * dby

    def fit(self, X, y, epochs=100, verbose=True):
        """
        Train the RNN

        Parameters:
        -----------
        X : array-like, shape = [n_sequences, seq_length, input_size]
            Training data
        y : array-like, shape = [n_sequences, seq_length, output_size]
            Target data
        epochs : int, default=100
            Number of training epochs
        verbose : bool, default=True
            Whether to print training progress
        """
        n_sequences = X.shape[0]

        for epoch in range(epochs):
            total_loss = 0

            for i in range(n_sequences):
                # Forward pass
                outputs, hidden_states = self.forward(X[i])

                # Calculate loss
                seq_loss = 0
                for t in range(len(outputs)):
                    seq_loss += np.sum((outputs[t] - y[i, t].reshape(-1, 1)) ** 2)

                total_loss += seq_loss

                # Backward pass
                self.backward(X[i], y[i], outputs, hidden_states)

            # Average loss
            avg_loss = total_loss / n_sequences
            self.loss_history.append(avg_loss)

            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")

    def predict(self, X, h_init=None):
        """
        Make predictions

        Parameters:
        -----------
        X : array-like
            Input sequence
        h_init : array-like, default=None
            Initial hidden state

        Returns:
        --------
        predictions : list
            Predicted outputs
        """
        outputs, _ = self.forward(X, h_init)
        return outputs

    def generate(self, seed_input, length, h_init=None):
        """
        Generate sequence using the trained model

        Parameters:
        -----------
        seed_input : array-like
            Initial input to start generation
        length : int
            Length of sequence to generate
        h_init : array-like, default=None
            Initial hidden state

        Returns:
        --------
        generated : list
            Generated sequence
        """
        if h_init is None:
            h = np.zeros((self.hidden_size, 1))
        else:
            h = h_init.copy()

        generated = []
        current_input = seed_input.copy()

        for _ in range(length):
            # Forward pass for single time step
            x = current_input.reshape(self.input_size, 1)
            h = np.tanh(np.dot(self.Wxh, x) + np.dot(self.Whh, h) + self.bh)
            y = np.dot(self.Why, h) + self.by

            generated.append(y.copy())

            # Use output as next input (for autoregressive generation)
            current_input = y.flatten()

        return generated


class LSTM:
    """
    Long Short-Term Memory (LSTM) implementation

    Parameters:
    -----------
    hidden_size : int
        Number of hidden units
    input_size : int
        Size of input features
    output_size : int
        Size of output
    learning_rate : float, default=0.001
        Learning rate for training
    """

    def __init__(self, hidden_size, input_size, output_size, learning_rate=0.001):
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        # Initialize weights
        self._initialize_weights()

        # Training history
        self.loss_history = []

    def _initialize_weights(self):
        """Initialize LSTM weights"""
        # Concatenated input size (input + hidden)
        concat_size = self.input_size + self.hidden_size

        # Forget gate weights
        self.Wf = np.random.randn(self.hidden_size, concat_size) * 0.01
        self.bf = np.zeros((self.hidden_size, 1))

        # Input gate weights
        self.Wi = np.random.randn(self.hidden_size, concat_size) * 0.01
        self.bi = np.zeros((self.hidden_size, 1))

        # Candidate values weights
        self.Wc = np.random.randn(self.hidden_size, concat_size) * 0.01
        self.bc = np.zeros((self.hidden_size, 1))

        # Output gate weights
        self.Wo = np.random.randn(self.hidden_size, concat_size) * 0.01
        self.bo = np.zeros((self.hidden_size, 1))

        # Output weights
        self.Wy = np.random.randn(self.output_size, self.hidden_size) * 0.01
        self.by = np.zeros((self.output_size, 1))

    def _sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def forward(self, inputs, h_prev=None, c_prev=None):
        """
        Forward pass through LSTM

        Parameters:
        -----------
        inputs : array-like
            Input sequence
        h_prev : array-like, default=None
            Previous hidden state
        c_prev : array-like, default=None
            Previous cell state

        Returns:
        --------
        outputs : list
            Outputs at each time step
        hidden_states : list
            Hidden states at each time step
        cell_states : list
            Cell states at each time step
        """
        if len(inputs.shape) == 2:
            inputs = inputs.reshape(inputs.shape[0], inputs.shape[1], 1)

        seq_length, input_size, batch_size = inputs.shape

        if h_prev is None:
            h_prev = np.zeros((self.hidden_size, batch_size))
        if c_prev is None:
            c_prev = np.zeros((self.hidden_size, batch_size))

        outputs = []
        hidden_states = []
        cell_states = []
        forget_gates = []
        input_gates = []
        candidate_values = []
        output_gates = []

        h = h_prev.copy()
        c = c_prev.copy()

        for t in range(seq_length):
            x = inputs[t].reshape(input_size, batch_size)

            # Concatenate input and previous hidden state
            concat = np.vstack([x, h])

            # Forget gate
            f = self._sigmoid(np.dot(self.Wf, concat) + self.bf)

            # Input gate
            i = self._sigmoid(np.dot(self.Wi, concat) + self.bi)

            # Candidate values
            c_tilde = np.tanh(np.dot(self.Wc, concat) + self.bc)

            # Update cell state
            c = f * c + i * c_tilde

            # Output gate
            o = self._sigmoid(np.dot(self.Wo, concat) + self.bo)

            # Update hidden state
            h = o * np.tanh(c)

            # Output
            y = np.dot(self.Wy, h) + self.by

            # Store states
            outputs.append(y.copy())
            hidden_states.append(h.copy())
            cell_states.append(c.copy())
            forget_gates.append(f.copy())
            input_gates.append(i.copy())
            candidate_values.append(c_tilde.copy())
            output_gates.append(o.copy())

        # Store for backpropagation
        self.forget_gates = forget_gates
        self.input_gates = input_gates
        self.candidate_values = candidate_values
        self.output_gates = output_gates

        return outputs, hidden_states, cell_states

    def predict(self, X):
        """Make predictions using trained LSTM"""
        outputs, _, _ = self.forward(X)
        return outputs


def create_sequence_data(seq_length=10, n_sequences=1000, input_size=1):
    """
    Create simple sequence prediction data
    Generate sine wave sequences
    """
    X = []
    y = []

    for _ in range(n_sequences):
        # Random starting point
        start = np.random.rand() * 2 * np.pi

        # Generate sine wave sequence
        t = np.linspace(start, start + 2*np.pi, seq_length + 1)
        sequence = np.sin(t)

        # Input: first seq_length points
        # Target: shifted by 1 (predict next point)
        X.append(sequence[:-1].reshape(-1, input_size))
        y.append(sequence[1:].reshape(-1, input_size))

    return np.array(X), np.array(y)


if __name__ == "__main__":
    # Example usage
    print("RNN Implementation Example:")

    # Create sequence data
    print("\nGenerating sequence data...")
    seq_length = 10
    n_sequences = 500
    input_size = 1
    output_size = 1
    hidden_size = 20

    X, y = create_sequence_data(seq_length, n_sequences, input_size)

    print(f"Training data shape: {X.shape}")
    print(f"Target data shape: {y.shape}")

    # Train Simple RNN
    print("\nTraining Simple RNN...")
    rnn = SimpleRNN(hidden_size, input_size, output_size, learning_rate=0.01)
    rnn.fit(X, y, epochs=50, verbose=True)

    # Test prediction
    test_input = X[0]
    predictions = rnn.predict(test_input)

    print(f"\nTest sequence length: {len(predictions)}")
    print(f"Sample prediction shape: {predictions[0].shape}")

    # Generate new sequence
    seed = X[0, 0]  # First point of first sequence
    generated = rnn.generate(seed, length=20)

    print(f"Generated sequence length: {len(generated)}")

    print("\nRNN training completed successfully!")
