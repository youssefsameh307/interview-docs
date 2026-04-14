# Day 1 — Solution & Explanation: Big-O Complexity Analysis

---

## Part 1: Classify the Complexity

**1a. O(1) — constant**
```python
def foo(n):
    return n * 2
```
One arithmetic operation. No loops, no recursion. Input size doesn't matter.

---

**1b. O(1) — constant**
```python
def foo(arr):
    return arr[0] + arr[-1]
```
Python lists support O(1) random access (they're backed by a contiguous array with an index). Accessing by index 0 or -1 is a single pointer dereference.

---

**1c. O(log n) — logarithmic**
```python
def foo(n):
    i = 1
    while i < n:
        i *= 2
```
`i` doubles each iteration: 1, 2, 4, 8, ..., until i ≥ n. The loop runs exactly ⌈log₂(n)⌉ times. Whenever you see a loop variable that *multiplies* (or divides) rather than increments, think log n.

---

**1d. O(n²) — quadratic**
```python
def foo(arr):
    for i in range(len(arr)):
        for j in range(len(arr)):
            print(arr[i], arr[j])
```
Outer loop: n iterations. Inner loop: n iterations each time. Total: n × n = n² operations.

---

**1e. O(n²) — quadratic**
```python
def foo(arr):
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            print(arr[i], arr[j])
```
The inner loop runs n-1, n-2, ..., 1, 0 times. Total = n(n-1)/2 = O(n²). Same class as 1d — the constant factor of 1/2 is dropped in Big-O.

---

**1f. O(2^n) — exponential**
```python
def foo(n):
    if n <= 1:
        return 1
    return foo(n - 1) + foo(n - 1)
```
Each call spawns exactly 2 recursive calls. The recursion tree has depth n, so total nodes = 2⁰ + 2¹ + ... + 2ⁿ = 2^(n+1) - 1 = O(2^n). This is the canonical exponential-time example.

Note: naive Fibonacci `fib(n-1) + fib(n-2)` is O(φ^n) ≈ O(1.618^n), slightly less than O(2^n), but both are exponential.

---

**1g. O(n log n)**
```python
def foo(arr):
    arr.sort()           # O(n log n) — Timsort
    seen = set()
    for x in arr:        # O(n) — linear scan
        seen.add(x)      # O(1) amortized per insert
```
The sort dominates. Total = O(n log n) + O(n) = O(n log n).

---

**1h. O(n³) — cubic**
```python
def foo(arr):
    result = []
    for i in range(len(arr)):
        for j in range(len(arr)):
            for k in range(len(arr)):
                result.append(...)
```
Three nested loops each running n times. Total = n³. Also note: `result` will contain n³ elements, so space complexity is also O(n³).

---

## Part 2: Ordering Functions (Slowest → Fastest Growth)

```
O(1) < O(log n) < O(sqrt(n)) < O(n) < O(n log n) < O(n²) < O(n³) < O(2^n) < O(n!)
```

**Key intuition for the boundary cases:**
- `sqrt(n)` vs `log n`: at n=1,000,000, log₂(n) ≈ 20, sqrt(n) = 1000. So log n grows much slower.
- `n log n` vs `n²`: at n=1000, n log n ≈ 10,000, n² = 1,000,000. That's 100× difference.
- `2^n` vs `n!`: n! grows faster. At n=20, 2^20 ≈ 1M, 20! ≈ 2.4 × 10^18.

---

## Part 3: Spot the Mistake

**3.1 — Wrong.**
Python lists are backed by a dynamic array (contiguous memory). Index access `arr[i]` is O(1) because it's a direct memory offset: `base_address + i * element_size`. O(n) access is a property of linked lists, not arrays.

**3.2 — Mostly correct, but imprecise.**
Python dict lookup is O(1) *amortized average case*. In the worst case (all keys hash to the same bucket), it degrades to O(n). In practice with a good hash function, you treat it as O(1).

**3.3 — Correct, it is O(n).**
The inner loop runs exactly 10 times regardless of n. 10 is a constant. So total operations = n × 10 = O(n). The constant 10 is dropped. This is a common trap: always check whether the inner loop bound depends on n.

**3.4 — Wrong.**
Naive recursive Fibonacci makes 2 recursive calls per call and has overlapping subproblems. The call tree has O(2^n) nodes. It is **O(φ^n) ≈ O(2^n)** (exponential), not O(n). With memoization (dynamic programming), it becomes O(n) — but that's a different algorithm.

---

## Part 4: Derive It Yourself

**1. Binary search — O(log n)**
At each step, the search space is halved. Starting from n elements: n → n/2 → n/4 → ... → 1. Number of halvings = log₂(n). Formally: after k steps, search space = n/2^k. We stop when n/2^k = 1, so k = log₂(n).

**2. Merge sort — O(n log n)**
The recursion tree has depth log n (we halve the array each level). At each level, we do O(n) total work across all merges (each element is processed once per level). Total = log n levels × O(n) work per level = O(n log n).

**3. Hash map insert — O(1) amortized average**
Hash the key: O(1). Index into the array: O(1). Handle collision (chaining or probing): O(1) average with a good load factor. Occasionally the table resizes: O(n) work, but amortized across n inserts = O(1) per insert.

**4. Minimum of unsorted array — O(n)**
You must examine every element — there's no structure to exploit. Lower bound is also O(n) because any unexamined element could be the minimum.

**5. Palindrome check — O(n)**
You need to compare at most n/2 character pairs (index 0 with n-1, index 1 with n-2, ...). O(n/2) = O(n).

---

## Part 5: Amortized Analysis

**5.1 — Total copy operations when inserting n elements into a doubling array:**

Copies happen only when the array is full and doubles:
- After capacity 1 fills: copy 1 element → new capacity 2
- After capacity 2 fills: copy 2 elements → new capacity 4
- After capacity 4 fills: copy 4 elements → new capacity 8
- ...
- After capacity n/2 fills: copy n/2 elements → new capacity n

Total copies = 1 + 2 + 4 + ... + n/2 = n - 1 (geometric series: a(r^k - 1)/(r-1) with a=1, r=2)

So total copies across all n inserts ≤ 2n = O(n).

**5.2 — Amortized cost per insert:**

Total work = n inserts + (n-1) copies ≈ 2n = O(n).
Amortized cost per insert = O(n) / n = **O(1)**.

The "accounting method" intuition: charge each insert 2 "tokens" — 1 to place the element, 1 to pay for its future copy when the array next doubles. No operation ever runs a deficit.

**5.3 — Fixed growth by 10: O(n) amortized per insert.**

With growth by 10, copies happen at capacities 10, 20, 30, ...:
- Total copies = 10 + 20 + 30 + ... + n = 10(1 + 2 + ... + n/10) = 10 × (n/10)(n/10 + 1)/2 ≈ n²/20

Amortized cost per insert = O(n²/20) / n = **O(n)**.

This is why doubling is critical. Doubling ensures the total copy work is O(n) across all inserts. Fixed growth makes it O(n²). The key insight: you want the expensive reallocation events to be rare enough that their cost amortizes away.

---

## The Big Picture

The hierarchy to internalize:
```
O(1) → O(log n) → O(sqrt n) → O(n) → O(n log n) → O(n²) → O(n³) → O(2^n) → O(n!)
```

**Interview heuristic for recognizing complexity:**
| What you see in the code | Likely complexity |
|---|---|
| No loops, direct access | O(1) |
| Loop variable doubles/halves | O(log n) |
| Single loop over input | O(n) |
| Sort call | O(n log n) |
| Nested loops over same input | O(n²) |
| Recursion that branches × 2 | O(2^n) |
| Binary search inside a loop | O(n log n) |
| Hash map lookup inside a loop | O(n) |
