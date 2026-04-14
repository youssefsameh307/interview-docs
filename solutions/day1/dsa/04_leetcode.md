# Day 1 — Solutions: Leetcode Hash Map Problems

---

## The Hash Map Pattern

Every problem in this set follows the same structural insight: somewhere in the brute-force solution there is a nested loop — an inner scan that searches for something. That inner scan is O(n), which makes the whole algorithm O(n²). A hash map replaces that inner scan with an O(1) lookup, collapsing the solution to O(n).

The skill is recognizing *what to store* in the hash map. The key is always the thing you are searching for, and the value is whatever information you need when you find it (an index, a count, a list of items). Once you train yourself to ask "what am I searching for inside this inner loop?", the hash map key reveals itself.

---

## Problem 1 — Two Sum

### The brute-force starting point

The obvious approach checks every pair: for each element nums[i], scan the rest of the array for an element that equals target - nums[i]. Two nested loops, O(n²).

The inner loop is doing one thing: searching for a specific value, the *complement* target - nums[i]. If you had a way to check "have I already seen this value?" in O(1), the inner loop disappears.

### The insight

As you walk through the array left to right, build a hash map of every value you have already visited, mapped to its index. When you arrive at nums[i], compute the complement target - nums[i] and check if it is already in the map. If yes, you found your pair. If no, record nums[i] in the map and move on.

This works in a single pass because the pair (i, j) will be discovered when you reach the later index — the earlier index is already in the map by then.

### Solution

```python
def two_sum(nums, target):
    seen = {}  # value -> index
    for i, num in enumerate(nums):
        complement = target - num
        if complement in seen:
            return [seen[complement], i]
        seen[num] = i
```

### Complexity

- **Time:** O(n) — one pass, each lookup is O(1) amortized.
- **Space:** O(n) — at most n entries in the hash map.

### What the hash map stores

Key = a number from the array. Value = its index. You are trading O(n) space for the ability to answer "have I seen the complement before, and where?" in O(1).

---

## Problem 2 — Group Anagrams

### What makes two strings anagrams?

Two strings are anagrams if and only if they contain exactly the same characters with exactly the same frequencies. "eat" and "tea" are anagrams because both have one 'e', one 'a', one 't'. The *order* of characters differs, but the *character inventory* is identical.

This means if you sort both strings, you get the same result: sorted("eat") = "aet", sorted("tea") = "aet". The sorted form is a canonical representation — a fingerprint that is identical for all anagrams of the same word and different for non-anagrams.

### The brute-force problem

Without hashing, you would need to compare every pair of strings to check if they are anagrams — O(n² · k) where k is the string length. The hash map lets you group them in one pass: use the sorted string as a key, and collect all strings that share that key.

### Solution — Sorted key approach

```python
from collections import defaultdict

def group_anagrams(strs):
    groups = defaultdict(list)
    for s in strs:
        key = tuple(sorted(s))
        groups[key].append(s)
    return list(groups.values())
```

### Why tuple(sorted(s)) and not just sorted(s)?

Python lists are not hashable — you cannot use a list as a dictionary key. `tuple(sorted(s))` converts the sorted list into a tuple, which is hashable. You could also use `"".join(sorted(s))` to get a string key; either works.

### Alternative — Character count key (avoids sorting)

Sorting each string takes O(k log k). You can avoid the sort by computing a character frequency count instead, which is O(k):

```python
from collections import defaultdict

def group_anagrams(strs):
    groups = defaultdict(list)
    for s in strs:
        count = [0] * 26
        for c in s:
            count[ord(c) - ord('a')] += 1
        groups[tuple(count)].append(s)
    return list(groups.values())
```

The key is now a 26-element tuple representing character frequencies. Two anagrams always produce the same frequency tuple. This is O(n · k) total instead of O(n · k log k).

### Complexity

- **Time:** O(n · k log k) with sorting, O(n · k) with counting (n = number of strings, k = max string length).
- **Space:** O(n · k) — storing all strings in the hash map.

---

## Problem 3 — Top K Frequent Elements

### Part A: O(n log n) — Sort by frequency

Count the frequency of each element, then sort by frequency and take the top k. Counting is O(n) using a hash map, sorting is O(m log m) where m is the number of unique elements (at most n).

```python
from collections import Counter

def top_k_frequent(nums, k):
    counts = Counter(nums)
    return [x for x, _ in counts.most_common(k)]
```

`Counter.most_common(k)` internally sorts, so this is O(n log n) in the worst case.

### Part B: O(n) — Bucket sort

The key insight is that the frequency of any element is bounded: the maximum possible frequency is n (the length of the array). This means you can use the frequency as an *array index* instead of sorting by it.

Create an array of buckets where bucket[i] holds all elements that appear exactly i times. The array has length n+1 (frequencies range from 0 to n). Then walk the buckets from right to left (highest frequency first) and collect elements until you have k.

This is called **bucket sort** — when the values you are sorting over have a known, bounded range, you can sort in O(n) by placing each item directly into its position.

```python
from collections import Counter

def top_k_frequent(nums, k):
    counts = Counter(nums)
    
    # buckets[i] = list of elements with frequency i
    buckets = [[] for _ in range(len(nums) + 1)]
    for num, freq in counts.items():
        buckets[freq].append(num)
    
    result = []
    for freq in range(len(buckets) - 1, 0, -1):
        for num in buckets[freq]:
            result.append(num)
            if len(result) == k:
                return result
    
    return result
```

### Why this is O(n) and not O(n log n)

No comparison sort is involved. You iterate through nums once to count (O(n)), iterate through the counts to fill buckets (O(m) where m <= n), then iterate through buckets to collect results (O(n) total since the bucket array has n+1 slots). Every step is linear.

### Complexity

- **Time:** O(n).
- **Space:** O(n) — the counter and the bucket array.

---

## Problem 4 — Longest Consecutive Sequence

### Why sorting does not count

Sorting would make this trivial — sort the array, then scan for consecutive runs. But sorting is O(n log n), and the problem demands O(n). So the challenge is: how do you find consecutive sequences without sorting?

### The insight: finding sequence starts

A consecutive sequence like [1, 2, 3, 4] has a *start* element: the element with no predecessor. 1 is a start because 0 is not in the array. 2, 3, 4 are not starts because their predecessors (1, 2, 3) are present.

If you put every element in a hash set, you can check "is n-1 in the set?" in O(1). An element n is a sequence start if and only if n-1 is *not* in the set. Once you find a start, you walk forward (n, n+1, n+2, ...) counting how far the sequence extends, which is also O(1) per step via set lookup.

### Why this is O(n) and not O(n²)

It looks like there is a nested loop — the outer loop iterates over all elements, and the inner while loop extends the sequence. But each element is visited by the inner loop at most once across the entire execution. An element that is *not* a sequence start is skipped by the outer loop (the `if num - 1 not in num_set` guard). An element that *is* a sequence start triggers the inner loop, which walks through its sequence exactly once. Since every element belongs to exactly one sequence, the total work across all inner-loop executions is O(n).

This is an example of **amortized O(n)**: the inner loop's total iterations across all outer-loop iterations sum to at most n.

### Solution

```python
def longest_consecutive(nums):
    num_set = set(nums)
    longest = 0
    
    for num in num_set:
        # only start counting from the beginning of a sequence
        if num - 1 not in num_set:
            current = num
            length = 1
            while current + 1 in num_set:
                current += 1
                length += 1
            longest = max(longest, length)
    
    return longest
```

### Complexity

- **Time:** O(n) — each element is checked as a potential start (O(1)), and each element is visited by the inner loop at most once across the entire execution.
- **Space:** O(n) — the hash set.

---

## Problem 5 — Subarray Sum Equals K

### The brute-force trap

The obvious approach: for every pair (i, j), compute the sum of nums[i..j] and check if it equals k. That is O(n²) pairs, and computing each sum is O(n) naively (O(1) with prefix sums), so O(n³) or O(n²). We want O(n).

### Prefix sums — the conceptual foundation

Define prefix[0] = 0 and prefix[i] = nums[0] + nums[1] + ... + nums[i-1]. The sum of any subarray nums[i..j-1] is prefix[j] - prefix[i].

So the question "how many subarrays sum to k?" becomes "how many pairs (i, j) with i < j satisfy prefix[j] - prefix[i] = k?"

Rearranging: prefix[i] = prefix[j] - k.

When you are standing at index j and have computed prefix[j], you need to know: *how many earlier prefix values equal prefix[j] - k?* This is exactly the kind of question a hash map answers in O(1).

### Why you store counts, not just existence

Consider nums = [1, 1, 1] with k = 2. The prefix sums are [0, 1, 2, 3]. At j=2, prefix[j] = 2, you look for prefix[j] - k = 0, which exists once (prefix[0] = 0) — that is the subarray [1, 1]. At j=3, prefix[j] = 3, you look for prefix[j] - k = 1, which exists once (prefix[1] = 1) — that is the subarray [1, 1] starting at index 1. Total: 2 subarrays.

But what if the same prefix sum appears multiple times? For nums = [0, 0, 0] with k = 0, the prefix sums are [0, 0, 0, 0]. At j=3, prefix[j] - k = 0, and 0 has appeared three times before (at indices 0, 1, 2). Each one represents a different subarray that sums to 0. So you need to count *how many times* each prefix sum has occurred, not just whether it has occurred.

### Solution

```python
from collections import defaultdict

def subarray_sum(nums, k):
    prefix_count = defaultdict(int)
    prefix_count[0] = 1  # empty prefix: sum 0 has occurred once
    
    current_sum = 0
    result = 0
    
    for num in nums:
        current_sum += num
        # how many earlier prefixes equal current_sum - k?
        result += prefix_count[current_sum - k]
        prefix_count[current_sum] += 1
    
    return result
```

### Why prefix_count[0] = 1?

This accounts for subarrays that start at index 0. If current_sum itself equals k, then current_sum - k = 0, and you need to count the "empty prefix" that represents taking the subarray from the very beginning. Without this initialization, you would miss subarrays that start at the first element.

### Why this handles negative numbers correctly

Prefix sums work regardless of whether individual elements are positive, negative, or zero. The relationship prefix[j] - prefix[i] = sum(nums[i..j-1]) holds unconditionally. Negative numbers just mean the prefix sum is not monotonically increasing, which is why you cannot use a sliding window (which relies on the sum growing as you expand the window and shrinking as you contract it). The prefix sum + hash map approach has no such assumption.

### Complexity

- **Time:** O(n) — one pass, each hash map operation is O(1).
- **Space:** O(n) — the hash map stores at most n+1 prefix sums.
