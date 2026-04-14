"""
Day 10 — Solution: Self-Attention Mechanism

Scaled dot-product attention: softmax(QK^T / sqrt(d_k)) V

The scaling by sqrt(d_k) is not cosmetic. If Q and K entries are ~N(0,1),
each dot product is a sum of d_k such products, so its variance is d_k.
Large dot products push softmax into saturation (near one-hot), which kills
gradients. Dividing by sqrt(d_k) normalizes the variance back to ~1.

Causal masking: add -inf to upper-triangular entries before softmax.
exp(-inf) = 0, so future tokens get zero attention weight. The remaining
entries still form a valid probability distribution because softmax
normalizes each row independently.

Multi-head: split the projected Q, K, V into h independent heads of
dimension d_k = d_model / h, run attention on each, concatenate, project.
Different heads learn to attend to different relationship types (syntactic,
semantic, positional, etc.) without interfering with each other.
"""

import numpy as np


def stable_softmax(z):
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def scaled_dot_product_attention(Q, K, V):
    """
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    Returns (output, weights) so tests can inspect the attention pattern.
    """
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)    # (n, n)
    weights = stable_softmax(scores)     # (n, n)
    output = weights @ V                 # (n, d_v)
    return output, weights


def causal_attention(Q, K, V):
    """
    Attention with lower-triangular causal mask.

    Mask the upper triangle of the score matrix with -inf before softmax.
    """
    n = Q.shape[0]
    d_k = Q.shape[-1]

    scores = Q @ K.T / np.sqrt(d_k)              # (n, n)

    # Create causal mask: -inf above diagonal, 0 on and below
    mask = np.triu(np.full((n, n), -np.inf), k=1)
    scores = scores + mask

    weights = stable_softmax(scores)               # (n, n)
    output = weights @ V                           # (n, d_v)
    return output, weights


def multi_head_attention(Q, K, V, W_Q, W_K, W_V, W_O, n_heads, causal=False):
    """
    Multi-head attention.

    1. Project Q, K, V
    2. Split into heads
    3. Attend per head
    4. Concatenate and project through W_O
    """
    n = Q.shape[0]
    d_model = Q.shape[1]
    d_k = d_model // n_heads

    # 1. Project
    Q_proj = Q @ W_Q    # (n, d_model)
    K_proj = K @ W_K
    V_proj = V @ W_V

    # 2. Reshape to (n, h, d_k) then transpose to (h, n, d_k)
    Q_heads = Q_proj.reshape(n, n_heads, d_k).transpose(1, 0, 2)  # (h, n, d_k)
    K_heads = K_proj.reshape(n, n_heads, d_k).transpose(1, 0, 2)
    V_heads = V_proj.reshape(n, n_heads, d_k).transpose(1, 0, 2)

    # 3. Attend per head
    head_outputs = []
    for h in range(n_heads):
        if causal:
            out_h, _ = causal_attention(Q_heads[h], K_heads[h], V_heads[h])
        else:
            out_h, _ = scaled_dot_product_attention(Q_heads[h], K_heads[h], V_heads[h])
        head_outputs.append(out_h)  # each is (n, d_k)

    # 4. Concatenate: (n, h*d_k) = (n, d_model)
    concat = np.concatenate(head_outputs, axis=1)

    # 5. Output projection
    output = concat @ W_O   # (n, d_model)
    return output


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_attention_output_shape():
    n, d_k, d_v = 5, 8, 8
    Q = np.random.randn(n, d_k)
    K = np.random.randn(n, d_k)
    V = np.random.randn(n, d_v)
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (n, d_v), f"Expected ({n}, {d_v}), got {out.shape}"
    assert weights.shape == (n, n), f"Expected ({n}, {n}), got {weights.shape}"


def test_attention_weights_sum_to_one():
    n, d_k = 6, 4
    Q = np.random.randn(n, d_k)
    K = np.random.randn(n, d_k)
    V = np.random.randn(n, d_k)
    _, weights = scaled_dot_product_attention(Q, K, V)
    row_sums = weights.sum(axis=1)
    assert np.allclose(row_sums, 1.0), f"Rows should sum to 1, got {row_sums}"


def test_attention_identical_qk():
    n, d = 4, 16
    np.random.seed(42)
    X = np.random.randn(n, d) * 3
    V = np.eye(n, d)[:, :d]
    _, weights = scaled_dot_product_attention(X, X, V)
    diag = np.diag(weights)
    row_max = weights.max(axis=1)
    assert np.allclose(diag, row_max), \
        f"Self-attention should be highest when Q==K, diag={diag}, max={row_max}"


def test_attention_scaling():
    n = 4
    np.random.seed(0)

    d_small = 4
    Q = np.random.randn(n, d_small)
    K = np.random.randn(n, d_small)
    V = np.random.randn(n, d_small)
    _, w_small = scaled_dot_product_attention(Q, K, V)

    d_large = 256
    Q2 = np.random.randn(n, d_large)
    K2 = np.random.randn(n, d_large)
    V2 = np.random.randn(n, d_large)
    _, w_large = scaled_dot_product_attention(Q2, K2, V2)

    def entropy(w):
        w_clip = np.clip(w, 1e-12, 1.0)
        return -np.sum(w_clip * np.log(w_clip), axis=1).mean()

    h_large = entropy(w_large)
    assert h_large > 0.3, \
        f"Large d_k attention entropy too low ({h_large:.3f}), scaling may be missing"


def test_causal_mask_shape():
    n, d = 5, 8
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    out, weights = causal_attention(Q, K, V)
    assert out.shape == (n, d)
    assert weights.shape == (n, n)


def test_causal_mask_upper_zero():
    n, d = 6, 4
    np.random.seed(42)
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    _, weights = causal_attention(Q, K, V)

    upper = np.triu(weights, k=1)
    assert np.allclose(upper, 0.0), \
        f"Upper triangular weights should be 0, max is {upper.max():.6f}"


def test_causal_mask_rows_sum_to_one():
    n, d = 5, 8
    np.random.seed(7)
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    _, weights = causal_attention(Q, K, V)
    row_sums = weights.sum(axis=1)
    assert np.allclose(row_sums, 1.0), f"Rows should sum to 1, got {row_sums}"


def test_causal_first_token():
    n, d = 4, 8
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    out, weights = causal_attention(Q, K, V)
    assert np.allclose(weights[0, 0], 1.0), \
        f"First token should attend only to itself, got {weights[0, 0]:.4f}"
    assert np.allclose(weights[0, 1:], 0.0), \
        f"First token should not attend to others, got {weights[0, 1:]}"


def test_causal_matches_full_on_last_token():
    n, d = 4, 8
    np.random.seed(42)
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    out_full, _ = scaled_dot_product_attention(Q, K, V)
    out_causal, _ = causal_attention(Q, K, V)
    assert np.allclose(out_full[-1], out_causal[-1], atol=1e-10), \
        "Last token output should match between causal and full attention"


def test_multi_head_shape():
    n, d_model, n_heads = 5, 16, 4
    np.random.seed(42)
    Q = np.random.randn(n, d_model)
    K = np.random.randn(n, d_model)
    V = np.random.randn(n, d_model)
    W_Q = np.random.randn(d_model, d_model) * 0.1
    W_K = np.random.randn(d_model, d_model) * 0.1
    W_V = np.random.randn(d_model, d_model) * 0.1
    W_O = np.random.randn(d_model, d_model) * 0.1

    out = multi_head_attention(Q, K, V, W_Q, W_K, W_V, W_O, n_heads)
    assert out.shape == (n, d_model), f"Expected ({n}, {d_model}), got {out.shape}"


def test_multi_head_identity_proj():
    n, d = 4, 8
    np.random.seed(42)
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    I = np.eye(d)

    out_mh = multi_head_attention(Q, K, V, I, I, I, I, n_heads=1)
    out_basic, _ = scaled_dot_product_attention(Q, K, V)
    assert np.allclose(out_mh, out_basic, atol=1e-10), \
        "1-head MHA with identity projections should match basic attention"


if __name__ == "__main__":
    tests = [test_attention_output_shape, test_attention_weights_sum_to_one,
             test_attention_identical_qk, test_attention_scaling,
             test_causal_mask_shape, test_causal_mask_upper_zero,
             test_causal_mask_rows_sum_to_one, test_causal_first_token,
             test_causal_matches_full_on_last_token,
             test_multi_head_shape, test_multi_head_identity_proj]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")
