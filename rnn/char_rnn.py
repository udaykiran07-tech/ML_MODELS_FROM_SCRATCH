"""
Character-level RNN for text generation.
"""

import numpy as np
import pickle


class CharRNN:
    """
    Character-level Recurrent Neural Network for text generation

    Parameters:
    -----------
    hidden_size : int, default=100
        Number of hidden units
    learning_rate : float, default=0.1
        Learning rate for training
    seq_length : int, default=25
        Length of sequences for training
    """

    def __init__(self, hidden_size=100, learning_rate=0.1, seq_length=25):
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.seq_length = seq_length

        # Vocabulary will be set when data is loaded
        self.vocab_size = None
        self.char_to_ix = None
        self.ix_to_char = None

        # Model parameters
        self.Wxh = None  # input to hidden
        self.Whh = None  # hidden to hidden
        self.Why = None  # hidden to output
        self.bh = None   # hidden bias
        self.by = None   # output bias

        # For Adagrad optimizer
        self.mWxh = None
        self.mWhh = None
        self.mWhy = None
        self.mbh = None
        self.mby = None

        # Training history
        self.loss_history = []

    def build_vocab(self, text):
        """
        Build vocabulary from text

        Parameters:
        -----------
        text : str
            Training text
        """
        chars = list(set(text))
        self.vocab_size = len(chars)
        self.char_to_ix = {ch: i for i, ch in enumerate(chars)}
        self.ix_to_char = {i: ch for i, ch in enumerate(chars)}

        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Unique characters: {''.join(chars)}")

    def initialize_parameters(self):
        """Initialize model parameters"""
        # Xavier initialization
        self.Wxh = np.random.randn(self.hidden_size, self.vocab_size) * 0.01
        self.Whh = np.random.randn(self.hidden_size, self.hidden_size) * 0.01
        self.Why = np.random.randn(self.vocab_size, self.hidden_size) * 0.01
        self.bh = np.zeros((self.hidden_size, 1))
        self.by = np.zeros((self.vocab_size, 1))

        # Initialize Adagrad memory
        self.mWxh = np.zeros_like(self.Wxh)
        self.mWhh = np.zeros_like(self.Whh)
        self.mWhy = np.zeros_like(self.Why)
        self.mbh = np.zeros_like(self.bh)
        self.mby = np.zeros_like(self.by)

    def forward_backward(self, inputs, targets, h_prev):
        """
        Forward and backward pass

        Parameters:
        -----------
        inputs : list
            List of input character indices
        targets : list
            List of target character indices
        h_prev : array
            Previous hidden state

        Returns:
        --------
        loss : float
            Cross-entropy loss
        h : array
            Final hidden state
        """
        xs, hs, ys, ps = {}, {}, {}, {}
        hs[-1] = np.copy(h_prev)
        loss = 0

        # Forward pass
        for t in range(len(inputs)):
            xs[t] = np.zeros((self.vocab_size, 1))
            xs[t][inputs[t]] = 1  # One-hot encoding

            hs[t] = np.tanh(np.dot(self.Wxh, xs[t]) + np.dot(self.Whh, hs[t-1]) + self.bh)
            ys[t] = np.dot(self.Why, hs[t]) + self.by
            ps[t] = np.exp(ys[t]) / np.sum(np.exp(ys[t]))  # Softmax

            loss += -np.log(ps[t][targets[t], 0])  # Cross-entropy loss

        # Backward pass
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)
        dh_next = np.zeros_like(hs[0])

        for t in reversed(range(len(inputs))):
            dy = np.copy(ps[t])
            dy[targets[t]] -= 1  # Backprop into y

            dWhy += np.dot(dy, hs[t].T)
            dby += dy

            dh = np.dot(self.Why.T, dy) + dh_next  # Backprop into h
            dh_raw = (1 - hs[t] * hs[t]) * dh  # Backprop through tanh

            dbh += dh_raw
            dWxh += np.dot(dh_raw, xs[t].T)
            dWhh += np.dot(dh_raw, hs[t-1].T)
            dh_next = np.dot(self.Whh.T, dh_raw)

        # Clip gradients to mitigate exploding gradients
        for dparam in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(dparam, -5, 5, out=dparam)

        # Update parameters with Adagrad
        for param, dparam, mem in zip([self.Wxh, self.Whh, self.Why, self.bh, self.by],
                                     [dWxh, dWhh, dWhy, dbh, dby],
                                     [self.mWxh, self.mWhh, self.mWhy, self.mbh, self.mby]):
            mem += dparam * dparam
            param += -self.learning_rate * dparam / np.sqrt(mem + 1e-8)

        return loss, hs[len(inputs)-1]

    def sample(self, h, seed_ix, n):
        """
        Sample a sequence of characters from the model

        Parameters:
        -----------
        h : array
            Initial hidden state
        seed_ix : int
            Seed character index
        n : int
            Number of characters to generate

        Returns:
        --------
        ixes : list
            List of character indices
        """
        x = np.zeros((self.vocab_size, 1))
        x[seed_ix] = 1
        ixes = []

        for t in range(n):
            h = np.tanh(np.dot(self.Wxh, x) + np.dot(self.Whh, h) + self.bh)
            y = np.dot(self.Why, h) + self.by
            p = np.exp(y) / np.sum(np.exp(y))

            # Sample from the distribution
            ix = np.random.choice(range(self.vocab_size), p=p.ravel())

            # Update input for next iteration
            x = np.zeros((self.vocab_size, 1))
            x[ix] = 1
            ixes.append(ix)

        return ixes

    def generate_text(self, seed_char, length=200):
        """
        Generate text starting with seed character

        Parameters:
        -----------
        seed_char : str
            Starting character
        length : int, default=200
            Length of text to generate

        Returns:
        --------
        generated_text : str
            Generated text
        """
        if seed_char not in self.char_to_ix:
            seed_char = list(self.char_to_ix.keys())[0]  # Use first char if seed not in vocab

        seed_ix = self.char_to_ix[seed_char]
        h = np.zeros((self.hidden_size, 1))

        char_indices = self.sample(h, seed_ix, length)
        generated_text = ''.join([self.ix_to_char[ix] for ix in char_indices])

        return generated_text

    def train(self, text, epochs=1000, print_every=100):
        """
        Train the character-level RNN

        Parameters:
        -----------
        text : str
            Training text
        epochs : int, default=1000
            Number of training epochs
        print_every : int, default=100
            Print progress every N epochs
        """
        # Build vocabulary if not already built
        if self.vocab_size is None:
            self.build_vocab(text)
            self.initialize_parameters()

        # Convert text to indices
        data = [self.char_to_ix[ch] for ch in text]

        n = 0  # Iteration counter
        p = 0  # Position in data

        h_prev = np.zeros((self.hidden_size, 1))  # Initialize hidden state

        smooth_loss = -np.log(1.0/self.vocab_size) * self.seq_length  # Initial loss

        for epoch in range(epochs):
            # Prepare inputs and targets
            if p + self.seq_length + 1 >= len(data) or n == 0:
                h_prev = np.zeros((self.hidden_size, 1))  # Reset RNN memory
                p = 0  # Go back to beginning of data

            inputs = data[p:p+self.seq_length]
            targets = data[p+1:p+self.seq_length+1]

            # Forward and backward pass
            loss, h_prev = self.forward_backward(inputs, targets, h_prev)
            smooth_loss = smooth_loss * 0.999 + loss * 0.001

            # Print progress and sample
            if n % print_every == 0:
                print(f'Epoch {epoch}, iteration {n}, loss: {smooth_loss:.4f}')

                # Sample from model
                sample_ix = self.sample(h_prev, inputs[0], 200)
                txt = ''.join(self.ix_to_char[ix] for ix in sample_ix)
                print(f'Sample: {txt[:100]}...\n')

            p += self.seq_length  # Move data pointer
            n += 1  # Increment iteration counter

            self.loss_history.append(smooth_loss)

    def save_model(self, filename):
        """Save the trained model"""
        model_data = {
            'Wxh': self.Wxh,
            'Whh': self.Whh,
            'Why': self.Why,
            'bh': self.bh,
            'by': self.by,
            'char_to_ix': self.char_to_ix,
            'ix_to_char': self.ix_to_char,
            'vocab_size': self.vocab_size,
            'hidden_size': self.hidden_size
        }

        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {filename}")

    def load_model(self, filename):
        """Load a trained model"""
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)

        self.Wxh = model_data['Wxh']
        self.Whh = model_data['Whh']
        self.Why = model_data['Why']
        self.bh = model_data['bh']
        self.by = model_data['by']
        self.char_to_ix = model_data['char_to_ix']
        self.ix_to_char = model_data['ix_to_char']
        self.vocab_size = model_data['vocab_size']
        self.hidden_size = model_data['hidden_size']

        print(f"Model loaded from {filename}")


def load_sample_text():
    """
    Load or create sample text for training
    """
    # Sample text for demonstration
    sample_text = """
    The quick brown fox jumps over the lazy dog. This pangram contains every letter of the alphabet.
    Machine learning is a subset of artificial intelligence that enables computers to learn and improve
    from experience without being explicitly programmed. Neural networks are inspired by the human brain
    and consist of interconnected nodes that process information. Deep learning uses neural networks with
    multiple layers to model complex patterns in data. Recurrent neural networks are particularly good
    at processing sequential data like text and speech. Character-level models can generate text by
    predicting the next character in a sequence. This approach can learn grammar, spelling, and even
    writing style from examples. The more data and training time available, the better the results.
    """

    return sample_text.strip()


def main():
    """
    Main function to demonstrate character-level RNN
    """
    print("Character-level RNN Text Generation")
    print("=" * 50)

    # Load training text
    text = load_sample_text()
    print(f"Training text length: {len(text)} characters")
    print(f"Sample text: {text[:100]}...")

    # Create and train model
    model = CharRNN(hidden_size=100, learning_rate=0.1, seq_length=25)

    print("\nTraining character-level RNN...")
    model.train(text, epochs=500, print_every=100)

    # Generate text samples
    print("\nGenerating text samples:")
    print("-" * 30)

    seed_chars = ['T', 'M', 'N', 'A']
    for seed in seed_chars:
        if seed in model.char_to_ix:
            generated = model.generate_text(seed, length=100)
            print(f"Seed '{seed}': {generated[:100]}...")
            print()

    # Save the model
    model.save_model('char_rnn_model.pkl')

    print("Character-level RNN training completed!")

    return model


if __name__ == "__main__":
    trained_model = main()
