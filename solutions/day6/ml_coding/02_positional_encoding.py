"""
Day 6 -- ML Coding Exercise 2: Positional Encoding (15 min)

Transformers have no built-in notion of position. Sinusoidal positional
encodings inject position information by adding a fixed pattern to each
token embedding.

For position pos and dimension index i:
    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

Each dimension oscillates at a different frequency. Low dimensions
change rapidly (high frequency), high dimensions change slowly
(low frequency). This creates a unique pattern for each position
that the model can use to infer relative positions.

Implement:
- sinusoidal_positional_encoding: compute the PE matrix
- apply_positional_encoding: add PE to input embeddings

Run: python 02_positional_encoding.py
"""

import numpy as np


def sinusoidal_positional_encoding(max_len, d_model):
    """
    Compute sinusoidal positional encodings.

    Args:
        max_len: maximum sequence length
        d_model: embedding dimension (must be even)

    Returns:
        PE matrix of shape (max_len, d_model)
    """
    PE = np.zeros((max_len, d_model))
    pos = np.arange(max_len)[:, np.newaxis]           # (max_len, 1)
    i = np.arange(0, d_model, 2)[np.newaxis, :]       # (1, d_model/2)
    angle = pos / (10000 ** (i / d_model))             # (max_len, d_model/2)
    PE[:, 0::2] = np.sin(angle)
    PE[:, 1::2] = np.cos(angle)
    return PE


def apply_positional_encoding(X, PE):
    """
    Add positional encoding to input embeddings.

    Args:
        X: input embeddings, shape (batch, seq_len, d_model)
        PE: positional encoding matrix, shape (max_len, d_model)

    Returns:
        X + PE[:seq_len], shape (batch, seq_len, d_model)
    """
    seq_len = X.shape[1]
    return X + PE[:seq_len]


# --- Tests -------------------------------------------------------------------

def test_pe_shape():
    PE = sinusoidal_positional_encoding(100, 64)
    assert PE.shape == (100, 64), f"Expected (100,64), got {PE.shape}"


def test_pe_range():
    """Values should be in [-1, 1] since they are sin/cos."""
    PE = sinusoidal_positional_encoding(50, 32)
    assert PE.min() >= -1.0 - 1e-9, f"Min should be >= -1, got {PE.min()}"
    assert PE.max() <= 1.0 + 1e-9, f"Max should be <= 1, got {PE.max()}"


def test_pe_position_zero():
    """Position 0: sin(0)=0 for even dims, cos(0)=1 for odd dims."""
    PE = sinusoidal_positional_encoding(10, 8)
    assert np.allclose(PE[0, 0::2], 0.0), f"Even dims at pos 0 should be 0: {PE[0, 0::2]}"
    assert np.allclose(PE[0, 1::2], 1.0), f"Odd dims at pos 0 should be 1: {PE[0, 1::2]}"


def test_pe_unique_positions():
    """Each position should have a distinct encoding."""
    PE = sinusoidal_positional_encoding(50, 64)
    for i in range(50):
        for j in range(i+1, 50):
            assert not np.allclose(PE[i], PE[j]), \
                f"Positions {i} and {j} should have different encodings"


def test_apply_pe():
    PE = sinusoidal_positional_encoding(100, 16)
    X = np.zeros((2, 10, 16))
    out = apply_positional_encoding(X, PE)
    assert out.shape == (2, 10, 16)
    assert np.allclose(out[0], PE[:10])
    assert np.allclose(out[1], PE[:10])


def test_apply_pe_additive():
    """PE should be added, not replace the input."""
    PE = sinusoidal_positional_encoding(100, 16)
    X = np.ones((1, 5, 16))
    out = apply_positional_encoding(X, PE)
    assert np.allclose(out, 1.0 + PE[:5])


if __name__ == "__main__":
    tests = [test_pe_shape, test_pe_range, test_pe_position_zero,
             test_pe_unique_positions, test_apply_pe, test_apply_pe_additive]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")
