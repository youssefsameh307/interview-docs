"""
Day 6 -- ML Coding Exercise 1: Self-Attention Mechanism (30 min)

Self-attention computes a weighted mix of value vectors for each
position in a sequence, where the weights are determined by the
similarity between query and key vectors.

Given input X of shape (batch, seq_len, d_model):
    Q = X @ W_Q    shape: (batch, seq_len, d_k)
    K = X @ W_K    shape: (batch, seq_len, d_k)
    V = X @ W_V    shape: (batch, seq_len, d_v)

    scores = Q @ K^T / sqrt(d_k)        shape: (batch, seq_len, seq_len)
    weights = softmax(scores, axis=-1)   shape: (batch, seq_len, seq_len)
    output = weights @ V                 shape: (batch, seq_len, d_v)

Optional: causal mask sets upper-triangle scores to -inf before softmax,
so position t can only attend to positions <= t.

Implement:
- scaled_dot_product_attention: core attention computation
- SingleHeadSelfAttention: learnable projections + attention
- MultiHeadSelfAttention: h parallel heads, concatenated + projected

Run: python 01_self_attention.py
"""

import numpy as np


def softmax(x, axis=-1):
    """Numerically stable softmax."""
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.

    Args:
        Q: queries,  shape (..., seq_len, d_k)
        K: keys,     shape (..., seq_len, d_k)
        V: values,   shape (..., seq_len, d_v)
        mask: optional boolean array, shape (..., seq_len, seq_len).
              True where attention is ALLOWED, False where it should
              be masked (set to -inf before softmax).

    Returns:
        output: shape (..., seq_len, d_v)
        weights: attention weights, shape (..., seq_len, seq_len)
    """
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-2, -1) / np.sqrt(d_k)

    if mask is not None:
        scores = np.where(mask, scores, -1e9)

    weights = softmax(scores, axis=-1)
    output = weights @ V
    return output, weights


class SingleHeadSelfAttention:
    def __init__(self, d_model, d_k, d_v):
        scale = np.sqrt(d_model)
        self.W_Q = np.random.randn(d_model, d_k) / scale
        self.W_K = np.random.randn(d_model, d_k) / scale
        self.W_V = np.random.randn(d_model, d_v) / scale

    def __call__(self, X, mask=None):
        Q = X @ self.W_Q
        K = X @ self.W_K
        V = X @ self.W_V
        output, _ = scaled_dot_product_attention(Q, K, V, mask=mask)
        return output


class MultiHeadSelfAttention:
    def __init__(self, d_model, n_heads):
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_v = d_model // n_heads
        self.d_model = d_model

        scale = np.sqrt(d_model)
        self.W_Q = [np.random.randn(d_model, self.d_k) / scale for _ in range(n_heads)]
        self.W_K = [np.random.randn(d_model, self.d_k) / scale for _ in range(n_heads)]
        self.W_V = [np.random.randn(d_model, self.d_v) / scale for _ in range(n_heads)]
        self.W_O = np.random.randn(n_heads * self.d_v, d_model) / scale

    def __call__(self, X, mask=None):
        heads = []
        for i in range(self.n_heads):
            Q = X @ self.W_Q[i]
            K = X @ self.W_K[i]
            V = X @ self.W_V[i]
            head_out, _ = scaled_dot_product_attention(Q, K, V, mask=mask)
            heads.append(head_out)

        concat = np.concatenate(heads, axis=-1)  # (batch, seq_len, n_heads * d_v)
        output = concat @ self.W_O               # (batch, seq_len, d_model)
        return output


def causal_mask(seq_len):
    """
    Create a causal (lower-triangular) mask.
    Returns mask of shape (seq_len, seq_len), True where attention allowed.
    """
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


# --- Tests -------------------------------------------------------------------

def test_sdpa_shape():
    B, T, d_k, d_v = 2, 5, 8, 8
    Q = np.random.randn(B, T, d_k)
    K = np.random.randn(B, T, d_k)
    V = np.random.randn(B, T, d_v)
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (B, T, d_v), f"Expected ({B},{T},{d_v}), got {out.shape}"
    assert weights.shape == (B, T, T), f"Expected ({B},{T},{T}), got {weights.shape}"


def test_sdpa_weights_sum_to_one():
    B, T, d_k = 2, 4, 8
    Q = np.random.randn(B, T, d_k)
    K = np.random.randn(B, T, d_k)
    V = np.random.randn(B, T, d_k)
    _, weights = scaled_dot_product_attention(Q, K, V)
    row_sums = weights.sum(axis=-1)
    assert np.allclose(row_sums, 1.0), f"Weights should sum to 1, got {row_sums}"


def test_sdpa_identical_qk():
    """When Q == K, self-similarity should produce near-uniform or peaked attention."""
    T, d_k = 3, 64
    X = np.random.randn(1, T, d_k)
    out, weights = scaled_dot_product_attention(X, X, X)
    for t in range(T):
        assert weights[0, t, t] >= weights[0, t].mean(), \
            f"Self-attention weight should be above average at position {t}"


def test_causal_mask_shape():
    m = causal_mask(4)
    assert m.shape == (4, 4)
    assert m[0, 0] == True
    assert m[0, 1] == False
    assert m[2, 1] == True
    assert m[3, 3] == True


def test_sdpa_causal():
    """With causal mask, future positions should get zero attention weight."""
    T, d_k = 4, 8
    Q = np.random.randn(1, T, d_k)
    K = np.random.randn(1, T, d_k)
    V = np.random.randn(1, T, d_k)
    mask = causal_mask(T)
    _, weights = scaled_dot_product_attention(Q, K, V, mask=mask)
    for i in range(T):
        for j in range(i+1, T):
            assert weights[0, i, j] < 1e-9, \
                f"Causal mask: position {i} should not attend to {j}"


def test_single_head_shape():
    B, T, d_model, d_k, d_v = 2, 5, 16, 8, 8
    attn = SingleHeadSelfAttention(d_model, d_k, d_v)
    X = np.random.randn(B, T, d_model)
    out = attn(X)
    assert out.shape == (B, T, d_v), f"Expected ({B},{T},{d_v}), got {out.shape}"


def test_multi_head_shape():
    B, T, d_model, n_heads = 2, 5, 16, 4
    mha = MultiHeadSelfAttention(d_model, n_heads)
    X = np.random.randn(B, T, d_model)
    out = mha(X)
    assert out.shape == (B, T, d_model), f"Expected ({B},{T},{d_model}), got {out.shape}"


def test_multi_head_causal():
    B, T, d_model, n_heads = 1, 4, 8, 2
    mha = MultiHeadSelfAttention(d_model, n_heads)
    X = np.random.randn(B, T, d_model)
    mask = causal_mask(T)
    out = mha(X, mask=mask)
    assert out.shape == (B, T, d_model)


if __name__ == "__main__":
    np.random.seed(42)
    tests = [test_sdpa_shape, test_sdpa_weights_sum_to_one,
             test_sdpa_identical_qk, test_causal_mask_shape,
             test_sdpa_causal, test_single_head_shape,
             test_multi_head_shape, test_multi_head_causal]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")
