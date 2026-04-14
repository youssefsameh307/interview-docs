# Day 1 — Solutions: The Master Theorem

---

## Q1 — Identify and Classify

> Algorithm: splits into 3 equal parts, recurses on all 3, linear scan to combine.

**Recurrence:** T(n) = 3·T(n/3) + O(n)

- a = 3 (three recursive calls)
- b = 3 (each subproblem is n/3)
- d = 1 (the linear scan touches every element once, O(n) = O(n^1))

b^d = 3^1 = 3. Compare a to b^d: 3 = 3 → **Case 2**

Result: **O(n^1 · log n) = O(n log n)**

Same complexity as merge sort, even though the structure is different (3-way split instead of 2-way). This is Case 2 again because the branching factor (3) and the shrinkage (3^1) still cancel exactly. Every level still does O(n) total work.

---

## Q2 — The Hidden Recurrence (Count Inversions)

### Part 1: Write the recurrence

The algorithm splits the array in half (two calls on n/2), then does a merge that scans both halves in one pass — O(n) work.

```
T(n) = 2·T(n/2) + O(n)
```

### Part 2: Apply the Master Theorem

a = 2, b = 2, d = 1

b^d = 2^1 = 2. a = b^d → **Case 2**

Result: **O(n log n)**

### Part 3: What is an inversion and why does this count them correctly?

An **inversion** is a pair of indices (i, j) where i < j but arr[i] > arr[j] — an element that appears earlier but is larger than a later element. In a fully sorted array there are 0 inversions. In a reverse-sorted array there are n(n-1)/2.

The algorithm counts inversions in three groups:
1. Inversions where both elements are in the left half → counted by the left recursive call
2. Inversions where both elements are in the right half → counted by the right recursive call
3. Inversions where the left element is larger than the right element → counted during the merge

Group 3 is the key insight. During the merge, both halves are already sorted. When you pick an element from the right half (because right[j] < left[i]), every remaining element in the left half (from index i to the end) forms an inversion with right[j] — because they are all larger than right[j] but appear before it in the original array. There are `len(left) - i` such elements, so you add that count in one shot.

Without sorting, you would not be able to count group 3 efficiently — you'd need to compare every left element against every right element, which is O(n²). The merge step gives you the count for free because the sorted order tells you exactly how many left elements are larger than a given right element.

### Part 4: Without the merge step

Without exploiting sorted order, you need to compare every pair (i, j) with i < j and check if arr[i] > arr[j]. That's O(n²) — a nested loop over all pairs.

The merge step is what drops it to O(n log n). The sorting and the counting happen simultaneously, which is why this algorithm is a modification of merge sort rather than a standalone algorithm.

---

## Q3 — Breaking the Theorem

### 3a. T(n) = T(n-1) + O(n)

**Why the theorem doesn't apply:** the subproblem size is n-1, not n/b. The Master Theorem requires the recurrence to divide the input by a constant factor b > 1. Subtracting a constant doesn't fit that form.

**Solve by expansion:**

```
T(n) = T(n-1) + n
     = T(n-2) + (n-1) + n
     = T(n-3) + (n-2) + (n-1) + n
     ...
     = T(1) + 2 + 3 + ... + n
     = 1 + 2 + 3 + ... + n
     = n(n+1)/2
```

Result: **O(n²)**

This recurrence describes an algorithm that does O(n) work then recurses on n-1. A concrete example: selection sort — find the minimum in O(n), place it, recurse on the remaining n-1 elements.

---

### 3b. T(n) = 2·T(n/2) + O(n log n)

**Why the theorem doesn't apply:** the combine work is O(n log n), which is not a clean polynomial O(n^d). The Master Theorem only accepts O(n^d) as the non-recursive term. n log n cannot be written as n^d for any fixed constant d.

**Solve by recursion tree:**

At level k: 2^k nodes, each handling n/2^k elements, combine work per node = (n/2^k) · log(n/2^k)

Total work at level k:
```
2^k · (n/2^k) · log(n/2^k)
= n · log(n/2^k)
= n · (log n - k)
```

Sum over all log n levels (k = 0 to log n):
```
Σ n·(log n - k)  for k = 0 to log n
= n · Σ (log n - k)
= n · (log n + (log n - 1) + (log n - 2) + ... + 0)
= n · (log n)(log n + 1)/2
= O(n log² n)
```

Result: **O(n log² n)**

---

### 3c. T(n) = T(√n) + O(1)

**Why the theorem doesn't apply:** the subproblem size is √n = n^(1/2). This is not n/b for any constant b — b would need to be √n itself, which changes with n.

**Solve by change of variable:**

Let m = log₂(n), so n = 2^m.

Then √n = 2^(m/2).

Define S(m) = T(2^m). The recurrence T(n) = T(√n) + O(1) becomes:

```
T(2^m) = T(2^(m/2)) + O(1)
S(m)   = S(m/2)     + O(1)
```

Now this fits the Master Theorem: a=1, b=2, d=0.

b^d = 2^0 = 1. a = b^d → Case 2.

S(m) = O(m^0 · log m) = O(log m)

Substitute back: m = log n

T(n) = S(log n) = **O(log log n)**

**Intuition check:** √n means the input doesn't halve — it gets square-rooted. The exponent halves each time: n → n^(1/2) → n^(1/4) → n^(1/8) → ... → 2. You reach 2 when the exponent hits 1/2^k = 1/log n, i.e. k = log log n steps. With O(1) work per step → O(log log n). This grows incredibly slowly — for n = 2^(65536), log log n is only 16.

---

## Q4 — Design the Algorithm

### Part 1: What recurrence gives O(n log² n)?

From Q3b we already saw that T(n) = 2·T(n/2) + O(n log n) gives O(n log² n).

You can verify: the combine work at each level is n · (log n - k), and summing over log n levels gives O(n log² n).

### Part 2: What does such an algorithm look like?

- Split the input into 2 equal halves (b = 2, a = 2)
- Recurse on each half
- The combine step costs O(n log n) — for example, it sorts the combined results, or does a merge that itself has a log n factor (e.g. a merge that calls binary search for each element)

A concrete example: an algorithm that splits an array in half, recurses on both halves, then merges using a procedure that for each element does a binary search into the other half. The binary search per element is O(log n), done n times = O(n log n) combine → T(n) = 2·T(n/2) + O(n log n) → O(n log² n).

### Part 3: Is there more than one recurrence?

Yes. T(n) = 3·T(n/3) + O(n log n) also gives O(n log² n).

a=3, b=3, d=1. b^d = 3^1 = 3. a = b^d → Case 2.

Result: O(n^1 · log n · log n) = **O(n log² n)** ✓

The pattern is clear: any recurrence where a = b^d and the combine work is O(n^d · log n) will give O(n^d · log² n) via Case 2. The extra log comes from the log n levels in the tree, multiplied by the log n already inside the combine work.

---

## Q5 — Strassen vs Naive

### Part 1: Naive divide-and-conquer matrix multiplication

Split each n×n matrix into four (n/2)×(n/2) blocks. To compute the product you need 8 block multiplications and 4 block additions.

Block multiplications: 8 recursive calls on matrices of size n/2.
Block additions: 4 additions, each scanning all (n/2)² entries → O(n²) total.

```
T(n) = 8·T(n/2) + O(n²)
```

### Part 2: Apply the Master Theorem to naive

a=8, b=2, d=2

b^d = 2^2 = 4. a=8 > b^d=4 → **Case 1**

Result: O(n^(log_2 8)) = O(n^3)

This matches the obvious O(n³) from three nested loops — good sanity check.

### Part 3: Strassen's algorithm

Strassen found a way to compute the same block product using only 7 multiplications instead of 8 (at the cost of more additions, but additions are cheaper asymptotically).

```
T(n) = 7·T(n/2) + O(n²)
```

a=7, b=2, d=2

b^d = 2^2 = 4. a=7 > b^d=4 → **Case 1**

Result: O(n^(log_2 7)) ≈ **O(n^2.807)**

### Part 4: When does Strassen win, and why isn't it used?

**Crossover point:** Strassen wins asymptotically for all n, but has large constant factors due to the additional additions and overhead. In practice the crossover is around n = 32–128 depending on the hardware and implementation. Below that, naive is faster despite being O(n³).

**Why it's rarely used in practice:**

1. **Numerical instability:** the additions and subtractions in Strassen's formulas amplify floating-point errors more than naive multiplication. For scientific computing this is a serious problem.

2. **Cache performance:** naive matrix multiplication has excellent cache locality with proper loop ordering (ikj order). Strassen's recursive structure breaks this and causes more cache misses.

3. **Parallelism:** naive multiplication is trivially parallelizable (each output cell is independent). Strassen's data dependencies make it harder to parallelize efficiently.

4. **Constant factors:** the 7 recursive calls have large constant factors. Libraries like BLAS achieve near-peak performance with naive multiplication through careful SIMD vectorization and cache blocking — they beat Strassen for all practical n.

For very large n (n > 10,000), some HPC libraries do use Strassen, but it's the exception.
