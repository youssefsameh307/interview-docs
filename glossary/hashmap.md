# Hash Map

## Summary

A hash map (also called a hash table or dictionary) is a data structure that maps keys to values with O(1) average-case time for insert, lookup, and delete.

**Core idea:** instead of scanning a list to find a key (O(n)), apply a hash function to the key to compute a direct index into an array. The key maps to its slot in O(1).

**The problem:** two different keys can hash to the same index — this is called a **collision**. The most common strategy to handle it is **chaining**: each array slot holds a linked list of (key, value) pairs. On collision, you append to the list. Lookup scans the chain until it finds the matching key.

**Load factor** (α = n/capacity) controls performance. When α gets too high, chains get long and lookup degrades toward O(n). The fix is **dynamic resizing**: when α exceeds a threshold (commonly 0.7), allocate a new array (typically 2× the size) and rehash all existing entries. This is O(n) work, but amortized across all inserts it costs O(1) per insert.

**Complexity summary:**

| Operation | Average | Worst case |
|---|---|---|
| Insert | O(1) amortized | O(n) — resize or long chain |
| Lookup | O(1) | O(n) — all keys collide |
| Delete | O(1) | O(n) |
| Space | O(n) | O(n) |

Worst case is rare in practice with a good hash function. Python's built-in `dict` uses open addressing (not chaining) with a more sophisticated scheme, but the complexity guarantees are the same.

---

## Implementation

```python
class HashMap:
    def __init__(self, initial_capacity=8, load_factor_threshold=0.7):
        self.capacity = initial_capacity
        self.load_factor_threshold = load_factor_threshold
        self.size = 0
        # Each bucket holds a list of [key, value] pairs (chaining)
        self.buckets = [[] for _ in range(self.capacity)]

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _hash(self, key):
        """Map a key to a bucket index."""
        return hash(key) % self.capacity

    def _resize(self):
        """Double the capacity and rehash all entries."""
        old_buckets = self.buckets
        self.capacity *= 2
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0  # will be re-incremented during re-insertion

        for bucket in old_buckets:
            for key, value in bucket:
                self.put(key, value)  # re-insert into the new table

    # ------------------------------------------------------------------ #
    # Public operations
    # ------------------------------------------------------------------ #

    def put(self, key, value):
        """
        Insert or update key → value.
        O(1) amortized average. O(n) on resize.
        """
        index = self._hash(key)
        bucket = self.buckets[index]

        # If key already exists, update in place
        for pair in bucket:
            if pair[0] == key:
                pair[1] = value
                return

        # Key not found — append new pair
        bucket.append([key, value])
        self.size += 1

        # Resize if load factor exceeded
        if self.size / self.capacity > self.load_factor_threshold:
            self._resize()

    def get(self, key):
        """
        Return the value for key, or None if not found.
        O(1) average.
        """
        index = self._hash(key)
        bucket = self.buckets[index]

        for k, v in bucket:
            if k == key:
                return v

        return None

    def delete(self, key):
        """
        Remove key from the map. Returns True if found, False otherwise.
        O(1) average.
        """
        index = self._hash(key)
        bucket = self.buckets[index]

        for i, (k, v) in enumerate(bucket):
            if k == key:
                bucket.pop(i)
                self.size -= 1
                return True

        return False

    def contains(self, key):
        """Return True if key exists in the map. O(1) average."""
        return self.get(key) is not None

    def keys(self):
        """Return all keys. O(n)."""
        result = []
        for bucket in self.buckets:
            for k, v in bucket:
                result.append(k)
        return result

    def values(self):
        """Return all values. O(n)."""
        result = []
        for bucket in self.buckets:
            for k, v in bucket:
                result.append(v)
        return result

    def __len__(self):
        return self.size

    def __repr__(self):
        pairs = []
        for bucket in self.buckets:
            for k, v in bucket:
                pairs.append(f"{k!r}: {v!r}")
        return "{" + ", ".join(pairs) + "}"
```

---

## Operation Walkthroughs

### put(key, value)

```
put("alice", 42)

1. index = hash("alice") % capacity        → e.g. index = 3
2. look at buckets[3]                      → [] (empty)
3. key not found in chain → append ["alice", 42]
4. size = 1, load factor = 1/8 = 0.125    → no resize needed

put("bob", 99)

1. index = hash("bob") % capacity          → e.g. index = 3  ← collision!
2. buckets[3] = [["alice", 42]]
3. scan chain: "alice" ≠ "bob" → not found
4. append ["bob", 99]
5. buckets[3] = [["alice", 42], ["bob", 99]]

put("alice", 7)   ← update existing key

1. index = hash("alice") % capacity        → index = 3
2. scan chain: pair[0] == "alice" → update pair[1] = 7
3. size unchanged
```

### get(key)

```
get("alice")

1. index = hash("alice") % capacity        → index = 3
2. scan buckets[3]: find pair where k == "alice"
3. return 7
```

### delete(key)

```
delete("bob")

1. index = hash("bob") % capacity          → index = 3
2. scan buckets[3]: find pair at position i where k == "bob"
3. bucket.pop(i) → remove it
4. size -= 1
5. return True
```

### _resize()

```
Triggered when size / capacity > 0.7

Example: capacity = 8, size = 6  →  6/8 = 0.75 > 0.7

1. save old_buckets (the 8-slot array)
2. new capacity = 16, create 16 empty buckets
3. for every (key, value) in old_buckets:
       call put(key, value) on the new table
       (re-computes hash with new capacity → entries redistribute)

Why rehash? hash(key) % 8 ≠ hash(key) % 16 in general.
Every entry must be re-placed into the new table.
```

---

## Why Amortized O(1) Insert

Each insert costs O(1) normally. A resize costs O(n) — but how often does it happen?

Starting from capacity 1, resizes happen at sizes: 1, 2, 4, 8, ..., n/2.
Copy costs at each resize: 1, 2, 4, ..., n/2.

Total copies = 1 + 2 + 4 + ... + n/2 = n - 1 < n.

So across n inserts: n (insert work) + n (copy work) = 2n = **O(n) total**.
Amortized per insert: O(n) / n = **O(1)**.

The doubling strategy is what makes this work. Growing by a fixed amount instead would make total copy work O(n²).

---

## Key Interview Points

- **Why not just use a sorted array?** Sorted array gives O(log n) lookup (binary search) but O(n) insert (shifting). Hash map gives O(1) for both at the cost of no ordering.
- **When hash map beats a nested loop:** any problem that asks "have I seen this before?" or "what is the count/index of X?" can replace an O(n) scan with an O(1) hash lookup, turning O(n²) into O(n).
- **Hash collisions in practice:** Python's `hash()` is deterministic within a process but randomized across runs (hash randomization) to prevent DoS via collision attacks.
- **Keys must be hashable:** in Python, mutable objects (lists, dicts) cannot be keys because their hash would change if mutated. Use tuples instead.
