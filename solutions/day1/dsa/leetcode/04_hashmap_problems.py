"""
Day 1 — Solutions: Leetcode Hash Map Patterns
================================================

Every problem below followed the same structural insight: somewhere in the
brute-force solution there is a nested loop — an inner scan that searches
for something. That inner scan is O(n), making the algorithm O(n²). A hash
map replaces that inner scan with an O(1) lookup, collapsing the solution
to O(n).

The skill is recognizing *what to store*. The key is the thing you search
for; the value is the information you need when you find it (an index, a
count, a list). Train yourself to ask: "what am I searching for inside
this inner loop?" — the hash map key reveals itself.

Run this file to execute the tests:
    python 04_hashmap_problems.py
"""

from collections import Counter, defaultdict


# ═══════════════════════════════════════════════════════════════════════════════
# Problem 1 — Two Sum
# ═══════════════════════════════════════════════════════════════════════════════
#
# The brute force checks every pair — O(n²). The inner loop searches for a
# complement (target - nums[i]). A hash map replaces that search with O(1).
#
# Walk left to right, recording each value → index. At nums[i], check if
# the complement is already in the map. The pair is always discovered when
# you reach the later element — the earlier one is already recorded.
#
# Hash map stores: value → index
# Time:  O(n)    Space: O(n)

def two_sum(nums: list[int], target: int) -> list[int]:
    seen = {}  # value -> index
    for i, num in enumerate(nums):
        complement = target - num
        if complement in seen:
            return [seen[complement], i]
        seen[num] = i


# ═══════════════════════════════════════════════════════════════════════════════
# Problem 2 — Group Anagrams
# ═══════════════════════════════════════════════════════════════════════════════
#
# Two strings are anagrams iff they share the same character frequencies.
# A canonical representation — sorted string or frequency tuple — becomes
# the hash map key. All strings mapping to the same key go in one bucket.
#
# The frequency-tuple approach avoids sorting each string (O(k) vs O(k log k)).
# A 26-element tuple counts each letter; two anagrams always produce the
# same tuple.
#
# Hash map stores: canonical_key → list of strings
# Time:  O(n·k)    Space: O(n·k)

def group_anagrams(strs: list[str]) -> list[list[str]]:
    groups = defaultdict(list)
    for s in strs:
        count = [0] * 26
        for c in s:
            count[ord(c) - ord('a')] += 1
        groups[tuple(count)].append(s)
    return list(groups.values())


# ═══════════════════════════════════════════════════════════════════════════════
# Problem 3 — Top K Frequent Elements
# ═══════════════════════════════════════════════════════════════════════════════
#
# O(n log n) is easy: count + sort. The O(n) insight is that the maximum
# possible frequency is len(nums), so you can use frequency as an array
# index — bucket sort.
#
# Create buckets[0..n] where buckets[f] holds elements appearing f times.
# Walk from highest bucket down, collecting until you have k elements.
# No comparison sort needed.
#
# Time:  O(n)    Space: O(n)

def top_k_frequent(nums: list[int], k: int) -> list[int]:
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


# ═══════════════════════════════════════════════════════════════════════════════
# Problem 4 — Longest Consecutive Sequence
# ═══════════════════════════════════════════════════════════════════════════════
#
# Sorting makes this trivial but costs O(n log n). The O(n) approach:
# put everything in a hash set. A number starts a sequence only if (num-1)
# is NOT in the set. From each start, walk forward via O(1) lookups.
#
# Each element is visited by the inner loop at most once across all outer
# iterations (amortized O(n)): non-starts are skipped, and each start's
# walk covers its sequence exactly once.
#
# Time:  O(n)    Space: O(n)

def longest_consecutive(nums: list[int]) -> int:
    num_set = set(nums)
    longest = 0

    for num in num_set:
        if num - 1 not in num_set:  # start of a sequence
            current = num
            length = 1
            while current + 1 in num_set:
                current += 1
                length += 1
            longest = max(longest, length)

    return longest


# ═══════════════════════════════════════════════════════════════════════════════
# Problem 5 — Subarray Sum Equals K
# ═══════════════════════════════════════════════════════════════════════════════
#
# prefix[j] - prefix[i] = sum(nums[i..j-1]). "Subarray sums to k" means
# prefix[i] = prefix[j] - k. So as you scan, count how many earlier prefix
# sums equal (current_sum - k). That count is exactly the number of
# subarrays ending here that sum to k.
#
# You store counts (not just existence) because the same prefix sum can
# appear multiple times, each representing a different subarray.
#
# Initialize prefix_count[0] = 1 — the "empty prefix" accounts for
# subarrays starting at index 0.
#
# This works with negative numbers because the prefix sum relationship
# holds unconditionally (unlike sliding window, which needs monotonicity).
#
# Hash map stores: prefix_sum → count of occurrences
# Time:  O(n)    Space: O(n)

def subarray_sum(nums: list[int], k: int) -> int:
    prefix_count = defaultdict(int)
    prefix_count[0] = 1  # empty prefix

    current_sum = 0
    result = 0

    for num in nums:
        current_sum += num
        result += prefix_count[current_sum - k]
        prefix_count[current_sum] += 1

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════════

def _normalize(groups):
    """Sort each group and sort the list of groups for order-independent comparison."""
    return sorted(sorted(g) for g in groups)


def _run_tests():
    tests = {
        # ── Two Sum ──
        "two_sum: basic": lambda: assert_eq(sorted(two_sum([2, 7, 11, 15], 9)), [0, 1]),
        "two_sum: not first pair": lambda: assert_eq(sorted(two_sum([3, 2, 4], 6)), [1, 2]),
        "two_sum: negatives": lambda: assert_eq(sorted(two_sum([-1, -2, -3, -4, -5], -8)), [2, 4]),
        "two_sum: duplicate values": lambda: assert_eq(sorted(two_sum([3, 3], 6)), [0, 1]),

        # ── Group Anagrams ──
        "group_anagrams: basic": lambda: assert_eq(
            _normalize(group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"])),
            _normalize([["ate", "eat", "tea"], ["bat"], ["nat", "tan"]])
        ),
        "group_anagrams: empty string": lambda: assert_eq(group_anagrams([""]), [[""]] ),
        "group_anagrams: single char": lambda: assert_eq(group_anagrams(["a"]), [["a"]]),
        "group_anagrams: no anagrams": lambda: assert_eq(
            _normalize(group_anagrams(["abc", "def", "ghi"])),
            _normalize([["abc"], ["def"], ["ghi"]])
        ),

        # ── Top K Frequent ──
        "top_k_frequent: basic": lambda: assert_eq(set(top_k_frequent([1, 1, 1, 2, 2, 3], 2)), {1, 2}),
        "top_k_frequent: single": lambda: assert_eq(top_k_frequent([1], 1), [1]),
        "top_k_frequent: all same freq": lambda: assert_eq(set(top_k_frequent([1, 2, 3], 3)), {1, 2, 3}),
        "top_k_frequent: negatives": lambda: assert_eq(set(top_k_frequent([-1, -1, -2, -2, -2, 3], 1)), {-2}),

        # ── Longest Consecutive ──
        "longest_consecutive: basic": lambda: assert_eq(longest_consecutive([100, 4, 200, 1, 3, 2]), 4),
        "longest_consecutive: long": lambda: assert_eq(longest_consecutive([0, 3, 7, 2, 5, 8, 4, 6, 0, 1]), 9),
        "longest_consecutive: empty": lambda: assert_eq(longest_consecutive([]), 0),
        "longest_consecutive: single": lambda: assert_eq(longest_consecutive([42]), 1),
        "longest_consecutive: no consec": lambda: assert_eq(longest_consecutive([10, 20, 30]), 1),
        "longest_consecutive: dupes": lambda: assert_eq(longest_consecutive([1, 2, 2, 3]), 3),
        "longest_consecutive: negatives": lambda: assert_eq(longest_consecutive([-3, -2, -1, 0, 1]), 5),

        # ── Subarray Sum Equals K ──
        "subarray_sum: basic": lambda: assert_eq(subarray_sum([1, 1, 1], 2), 2),
        "subarray_sum: multiple ways": lambda: assert_eq(subarray_sum([1, 2, 3], 3), 2),
        "subarray_sum: negatives": lambda: assert_eq(subarray_sum([-1, -1, 1], 0), 1),
        "subarray_sum: single match": lambda: assert_eq(subarray_sum([5], 5), 1),
        "subarray_sum: single no match": lambda: assert_eq(subarray_sum([5], 3), 0),
        "subarray_sum: all zeros": lambda: assert_eq(subarray_sum([0, 0, 0], 0), 6),
        "subarray_sum: negative k": lambda: assert_eq(subarray_sum([1, -1, 1, -1], -1), 3),
    }

    passed = failed = errors = 0
    for name, test in tests.items():
        try:
            test()
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {name}: {e}")
            errors += 1

    print(f"\n{passed} passed, {failed} failed, {errors} errors out of {len(tests)} tests.")


def assert_eq(actual, expected):
    if actual != expected:
        raise Exception(f"expected {expected}, got {actual}")


if __name__ == "__main__":
    _run_tests()
