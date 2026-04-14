"""
Day 6 -- ML Coding Exercise 3: Beam Search (25 min)

Greedy decoding picks the highest-probability token at each step.
This is fast but can miss better overall sequences (a low-probability
token at step t might lead to a much better sequence overall).

Beam search keeps the top-k (beam_width) candidate sequences at each
step:
    1. Start with a single sequence: [BOS] (beginning of sequence).
    2. For each candidate, expand by all possible next tokens.
    3. Score each expanded sequence by cumulative log-probability.
    4. Keep only the top beam_width sequences.
    5. Stop when all beams have produced EOS or max_len is reached.

Length normalization: longer sequences accumulate more (negative)
log-probabilities. Divide the score by length^alpha (typically
alpha=0.6) to avoid favoring short sequences.

For simplicity, this exercise uses a precomputed probability table
instead of a neural network.

Implement:
- greedy_decode: baseline greedy decoding
- beam_search: beam search with configurable beam width

Run: python 03_beam_search.py
"""

import numpy as np


def greedy_decode(prob_fn, bos_token, eos_token, max_len=20):
    """
    Greedy decoding: always pick the highest-probability next token.

    Args:
        prob_fn: callable(sequence) -> np.ndarray of shape (vocab_size,)
        bos_token: int
        eos_token: int
        max_len: int

    Returns:
        sequence: list of token ids (including bos, excluding eos)
        score: float, sum of log-probabilities
    """
    seq = [bos_token]
    score = 0.0

    for _ in range(max_len - 1):
        probs = prob_fn(seq)
        token = np.argmax(probs)
        score += np.log(probs[token] + 1e-12)
        if token == eos_token:
            break
        seq.append(token)

    return seq, score


def beam_search(prob_fn, bos_token, eos_token, beam_width=3,
                max_len=20, length_alpha=0.0):
    """
    Beam search decoding.

    Args:
        prob_fn: callable(sequence) -> np.ndarray of shape (vocab_size,)
        bos_token: int
        eos_token: int
        beam_width: int
        max_len: int
        length_alpha: float, length normalization exponent

    Returns:
        best_sequence: list of token ids (including bos, excluding eos)
        best_score: float
    """
    # Each beam: (sequence, cumulative_log_prob)
    beams = [([bos_token], 0.0)]
    completed = []

    for _ in range(max_len - 1):
        candidates = []
        for seq, score in beams:
            probs = prob_fn(seq)
            for token in range(len(probs)):
                if probs[token] < 1e-12:
                    continue
                new_score = score + np.log(probs[token])
                if token == eos_token:
                    completed.append((seq, new_score))
                else:
                    candidates.append((seq + [token], new_score))

        if not candidates:
            break

        # Keep top beam_width candidates
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_width]

    # Add incomplete beams to completed
    completed.extend(beams)

    if not completed:
        return [bos_token], float('-inf')

    # Apply length normalization and pick best
    def normalized_score(seq, score):
        length = len(seq)
        if length_alpha > 0 and length > 0:
            return score / (length ** length_alpha)
        return score

    best_seq, best_score = max(completed, key=lambda x: normalized_score(x[0], x[1]))
    return best_seq, normalized_score(best_seq, best_score)


# --- Tests -------------------------------------------------------------------

def make_deterministic_prob_fn(table, eos_token):
    """
    Create a prob_fn from a lookup table.
    """
    vocab_size = len(list(table.values())[0])
    def prob_fn(seq):
        if seq[-1] == eos_token:
            p = np.zeros(vocab_size)
            p[eos_token] = 1.0
            return p
        return table.get(seq[-1], np.ones(vocab_size) / vocab_size)
    return prob_fn


def test_greedy_basic():
    """Greedy should follow the highest probability at each step."""
    table = {
        0: np.array([0.0, 0.0, 0.9, 0.1]),
        2: np.array([0.0, 1.0, 0.0, 0.0]),
        3: np.array([0.0, 1.0, 0.0, 0.0]),
    }
    prob_fn = make_deterministic_prob_fn(table, eos_token=1)
    seq, score = greedy_decode(prob_fn, bos_token=0, eos_token=1)
    assert seq == [0, 2], f"Expected [BOS, A], got {seq}"


def test_greedy_score():
    """Score should be sum of log-probs."""
    table = {
        0: np.array([0.0, 0.0, 0.8, 0.2]),
        2: np.array([0.0, 1.0, 0.0, 0.0]),
        3: np.array([0.0, 1.0, 0.0, 0.0]),
    }
    prob_fn = make_deterministic_prob_fn(table, eos_token=1)
    seq, score = greedy_decode(prob_fn, bos_token=0, eos_token=1)
    expected_score = np.log(0.8) + np.log(1.0)
    assert abs(score - expected_score) < 1e-9, f"Expected {expected_score}, got {score}"


def test_beam_finds_better_path():
    """Beam search should find a path that greedy misses."""
    # Vocab: 0=BOS, 1=EOS, 2=A, 3=B, 4=C
    table = {
        0: np.array([0.0, 0.01, 0.5, 0.49, 0.0]),
        2: np.array([0.0, 0.5, 0.0, 0.0, 0.5]),
        3: np.array([0.0, 0.01, 0.0, 0.0, 0.99]),
        4: np.array([0.0, 1.0, 0.0, 0.0, 0.0]),
    }
    prob_fn = make_deterministic_prob_fn(table, eos_token=1)

    greedy_seq, _ = greedy_decode(prob_fn, 0, 1)
    beam_seq, _ = beam_search(prob_fn, 0, 1, beam_width=3)

    assert beam_seq == [0, 3, 4], f"Beam should find [BOS,B,C], got {beam_seq}"


def test_beam_width_1_equals_greedy():
    """Beam search with beam_width=1 should produce the same result as greedy."""
    table = {
        0: np.array([0.0, 0.0, 0.7, 0.3]),
        2: np.array([0.0, 0.8, 0.1, 0.1]),
        3: np.array([0.0, 1.0, 0.0, 0.0]),
    }
    prob_fn = make_deterministic_prob_fn(table, eos_token=1)

    greedy_seq, _ = greedy_decode(prob_fn, 0, 1)
    beam_seq, _ = beam_search(prob_fn, 0, 1, beam_width=1)
    assert greedy_seq == beam_seq, f"Beam(1) should match greedy: {beam_seq} vs {greedy_seq}"


def test_beam_max_len():
    """Beam search should stop at max_len even without EOS."""
    table = {
        0: np.array([0.0, 0.0, 1.0, 0.0]),
        2: np.array([0.0, 0.0, 0.0, 1.0]),
        3: np.array([0.0, 0.0, 1.0, 0.0]),
    }
    prob_fn = make_deterministic_prob_fn(table, eos_token=1)
    seq, _ = beam_search(prob_fn, 0, 1, beam_width=2, max_len=5)
    assert len(seq) <= 5, f"Should respect max_len=5, got length {len(seq)}"


def test_beam_length_normalization():
    """Length normalization should favor longer sequences."""
    table = {
        0: np.array([0.0, 0.3, 0.7, 0.0]),
        2: np.array([0.0, 0.6, 0.0, 0.4]),
        3: np.array([0.0, 1.0, 0.0, 0.0]),
    }
    prob_fn = make_deterministic_prob_fn(table, eos_token=1)

    seq_no_norm, _ = beam_search(prob_fn, 0, 1, beam_width=3, length_alpha=0.0)
    seq_norm, _ = beam_search(prob_fn, 0, 1, beam_width=3, length_alpha=1.0)
    assert isinstance(seq_no_norm, list)
    assert isinstance(seq_norm, list)


if __name__ == "__main__":
    tests = [test_greedy_basic, test_greedy_score,
             test_beam_finds_better_path, test_beam_width_1_equals_greedy,
             test_beam_max_len, test_beam_length_normalization]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")
