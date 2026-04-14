# Google ML Engineer Interview — 3-Week Prep Plan

> **Philosophy:** Week 1 builds foundations, Week 2 deepens and connects, Week 3 sharpens and simulates. Every day has a primary focus and a secondary focus. Primary gets ~4 hours, secondary gets ~2 hours. Rest day on Sundays — your brain consolidates during rest.

---

## WEEK 1 — Foundations

The goal this week is to get your DSA muscle memory back and rebuild ML fundamentals from first principles. No shortcuts, no "I kinda know this." Prove you know it by implementing it.

---

### Day 1 (Mon) — Arrays, Hashing, Complexity Analysis

**Primary: DSA (4h)**
- Review Big-O from scratch: constant → log → linear → n log n → quadratic → exponential
- Master the Master Theorem for recurrences: T(n) = aT(n/b) + O(n^d)
- Amortized analysis: aggregate method, accounting method (dynamic array resize is the canonical example)
- **Implement from scratch:** hash map with chaining, dynamic resizing with amortized O(1) insert
- **Leetcode (5 problems):** Two Sum, Group Anagrams, Top K Frequent Elements, Longest Consecutive Sequence, Subarray Sum Equals K
- Pattern focus: **hash map as O(1) lookup to eliminate nested loops**

**Secondary: ML Fundamentals (2h)**
- Derive linear regression from MLE with Gaussian noise assumption → you get MSE
- Derive ridge regression from MAP with Gaussian prior → you get L2 regularization
- Derive lasso from MAP with Laplace prior → you get L1 regularization
- **Key insight to internalize:** every loss function + regularizer pair corresponds to a probabilistic model. If someone asks "why MSE?", your answer is "because we're assuming Gaussian noise."

---

### Day 2 (Tue) — Sorting, Two Pointers, Sliding Window

**Primary: DSA (4h)**
- Implement merge sort and quicksort from scratch (no reference). Time yourself.
- Understand: merge sort stable O(n log n) guaranteed, O(n) space. Quicksort unstable O(n log n) expected, O(1) space, O(n²) worst-case. Median-of-three pivot selection.
- Why O(n log n) is optimal for comparison sorts: information-theoretic argument (n! leaves in decision tree → height ≥ log(n!) = Θ(n log n))
- **Leetcode (5 problems):** Merge Intervals, Sort Colors (Dutch National Flag), 3Sum, Container With Most Water, Minimum Window Substring
- Pattern focus: **sorting as preprocessing + two pointer sweep**, **sliding window for substring/subarray problems**

**Secondary: ML Fundamentals (2h)**
- Bias-variance decomposition — derive it. E[(y - f̂(x))²] = Bias²(f̂) + Var(f̂) + σ² (irreducible noise)
- Walk through concrete example: polynomial regression degree 1 (high bias) vs degree 20 (high variance) on a sine wave
- Connect to regularization: increasing λ → increase bias, decrease variance. The sweet spot minimizes total error.
- Overfitting detection: training loss keeps dropping, validation loss rises. Early stopping selects the epoch at the sweet spot.

---

### Day 3 (Wed) — Binary Trees, BSTs, Recursion

**Primary: DSA (4h)**
- Implement BST: insert, delete (3 cases), search, in-order/pre-order/post-order traversal
- Understand AVL trees: balance factor, single rotation, double rotation. When each is triggered.
- **Key pattern:** most tree problems reduce to "recurse on left, recurse on right, combine results." The art is defining what to return from each subtree.
- **Leetcode (5 problems):** Validate BST, Lowest Common Ancestor, Binary Tree Maximum Path Sum, Serialize/Deserialize Binary Tree, Kth Smallest Element in BST
- Pattern focus: **recursive return values as subtree summaries**, **in-order traversal of BST gives sorted order**

**Secondary: ML Fundamentals (2h)**
- Logistic regression from scratch: sigmoid, binary cross-entropy loss, gradient derivation
- Why cross-entropy and not MSE for classification: MSE with sigmoid creates a non-convex loss landscape (flat regions where σ is near 0 or 1 → gradient vanishes). Cross-entropy doesn't have this problem because the log cancels the exp in the sigmoid.
- Multi-class: softmax + categorical cross-entropy. Derive the gradient — it's beautifully simple: ŷ - y.
- **Code it:** implement logistic regression with numpy only. Binary classification on a toy dataset.

---

### Day 4 (Thu) — Heaps, Priority Queues, Greedy

**Primary: DSA (4h)**
- Implement min-heap from scratch: insert (bubble up), extract-min (bubble down), heapify
- **Key insight:** heapify is O(n), not O(n log n) — the sum of heights is O(n) because most nodes are near the bottom. Be able to explain this.
- Priority queue applications: merge K sorted lists, find median in a stream (two-heap trick), task scheduling
- **Leetcode (5 problems):** Merge K Sorted Lists, Find Median from Data Stream, Task Scheduler, Kth Largest Element, Reorganize String
- Pattern focus: **heap for "k-th" problems and streaming problems**, **greedy with proof by exchange argument**

**Secondary: ML Fundamentals (2h)**
- Decision trees: information gain (entropy-based) vs Gini impurity. Derive both.
- Why entropy: it's the expected number of bits to encode the label. Splitting should reduce this.
- Random forests: bagging + feature subsampling. Why feature subsampling decorrelates trees (reduces variance of the ensemble average)
- Gradient boosting: each tree fits the residual of the ensemble so far. This is gradient descent in function space. The learning rate shrinks each tree's contribution (regularization via shrinkage).

---

### Day 5 (Fri) — Graphs: BFS, DFS, Topological Sort

**Primary: DSA (4h)**
- Implement adjacency list representation, BFS (queue), DFS (stack/recursion)
- Topological sort: Kahn's algorithm (BFS with in-degree tracking) and DFS-based (finish time ordering)
- Cycle detection: DFS coloring (white/gray/black) for directed graphs, union-find for undirected
- **Leetcode (5 problems):** Number of Islands, Course Schedule (I and II), Clone Graph, Word Ladder, Pacific Atlantic Water Flow
- Pattern focus: **grid problems as implicit graphs**, **topological sort for dependency ordering** (this maps directly to ML pipeline scheduling)

**Secondary: ML Fundamentals (2h)**
- SVMs: maximum margin classifier. The dual formulation and why it matters (kernel trick). RBF kernel maps to infinite-dimensional space — understand this intuitively (Taylor expansion of exp gives infinite polynomial features).
- KNN: curse of dimensionality — in high dimensions, all points are roughly equidistant. This is why KNN fails on raw pixels but works on learned embeddings.
- **Code it:** implement KNN from scratch with numpy. Use vectorized distance computation (cdist or manual broadcasting).

---

### Day 6 (Sat) — Dynamic Programming

**Primary: DSA (5h)** — DP deserves extra time, it's the hardest pattern
- Framework: define state, define transition, define base case, decide top-down vs bottom-up
- 1D DP: climbing stairs, house robber, coin change
- 2D DP: longest common subsequence, edit distance, unique paths
- Interval DP, knapsack variants
- **Leetcode (6 problems):** Coin Change, Longest Increasing Subsequence, Edit Distance, Word Break, Partition Equal Subset Sum, Longest Common Subsequence
- **The meta-skill:** when you see a problem, ask "can I define a subproblem such that the optimal solution to the big problem uses optimal solutions to subproblems?" If yes → DP.

**Secondary: ML Coding (1h)**
- Implement K-means from scratch: random initialization, assignment step, update step, convergence check
- Know K-means++ initialization: first center random, subsequent centers chosen with probability proportional to squared distance from nearest existing center. This gives O(log k) approximation guarantee.

---

### Day 7 (Sun) — Rest

Light review only. Skim your notes from the week. Go for a walk. Your brain needs consolidation time — this is when memories move from hippocampus to cortex.

---

## WEEK 2 — Deepening & Connecting

This week you go deeper on advanced DSA patterns, start serious ML coding practice, and build your GenAI/systems knowledge. The theme is connecting ideas across domains.

---

### Day 8 (Mon) — Tries, Union-Find, Advanced Hashing

**Primary: DSA (4h)**
- Implement a trie: insert, search, prefix search, delete
- When trie > hash map: prefix enumeration, autocomplete, longest common prefix. Time complexity is O(k) for key length k regardless of dataset size — same as hash map for exact lookup, but tries win for prefix operations.
- Union-Find with path compression + union by rank: nearly O(α(n)) per operation (inverse Ackermann, effectively constant)
- **Leetcode (5 problems):** Implement Trie, Word Search II, Design Add and Search Words, Number of Connected Components (Union-Find), Redundant Connection
- Pattern focus: **trie for string prefix problems**, **union-find for dynamic connectivity**

**Secondary: ML Coding (2h)**
- Implement a 2-layer MLP forward pass AND backward pass from scratch in numpy
- Forward: X → (XW₁ + b₁) → ReLU → (HW₂ + b₂) → softmax → loss
- Backward: compute ∂L/∂W₂, ∂L/∂b₂, ∂L/∂W₁, ∂L/∂b₁ using the chain rule step by step
- Train it on a toy dataset (e.g., sklearn's make_moons). Verify gradients with numerical differentiation.
- **This is critical.** If they ask you to code a neural network from scratch, you need to do it fluently.

---

### Day 9 (Tue) — Binary Search, Monotonic Stack

**Primary: DSA (4h)**
- Binary search variants: find first/last occurrence, search in rotated array, binary search on answer (min/max optimization)
- **Binary search on answer** is the most underrated pattern: "what's the minimum X such that condition(X) is true?" → binary search the answer space. This shows up disguised as capacity/allocation/scheduling problems.
- Monotonic stack: next greater element, largest rectangle in histogram, trapping rain water
- **Leetcode (5 problems):** Search in Rotated Sorted Array, Find Minimum in Rotated Array, Koko Eating Bananas (binary search on answer), Largest Rectangle in Histogram, Daily Temperatures
- Pattern focus: **binary search on answer for optimization**, **monotonic stack for "next greater/smaller" problems**

**Secondary: Deep Learning Theory (2h)**
- CNNs deep dive: convolution as cross-correlation with learned filters. Parameter sharing → translation equivariance. Receptive field = how much input one output pixel "sees." Receptive field grows with depth (multiplicatively with stride, additively with kernel size).
- ResNets: skip connections let gradients flow through identity path. Deeper insight — loss landscape smoothing (Li et al.). Even deeper — residual learning biases toward learning small perturbations of identity, which is easier.
- BatchNorm: normalizes per-channel across the batch. Reduces internal covariate shift (original claim) but more recent understanding: it smooths the loss landscape, making larger learning rates stable.

---

### Day 10 (Wed) — Graph Algorithms: Dijkstra, Bellman-Ford, MST

**Primary: DSA (4h)**
- Dijkstra's algorithm with min-heap: O((V+E) log V). Why it fails with negative edges (greedy assumption violated).
- Bellman-Ford: O(VE), handles negative edges, detects negative cycles. Relax all edges V-1 times.
- MST: Kruskal's (sort edges + union-find) vs Prim's (grow tree with min-heap). Both O(E log V).
- **Leetcode (5 problems):** Network Delay Time (Dijkstra), Cheapest Flights Within K Stops (Bellman-Ford variant), Min Cost to Connect All Points (MST), Path with Maximum Probability, Swim in Rising Water
- Pattern focus: **shortest path = Dijkstra/BFS, connectivity = Union-Find/DFS**

**Secondary: Transformers & Attention (2h)**
- Self-attention from scratch: Q = XWq, K = XWk, V = XWv. Attention(Q,K,V) = softmax(QK^T / √dk) V
- Why scale by √dk: dot products of random vectors have variance dk, scaling keeps softmax from saturating
- Multi-head: split into h heads, each with smaller dimension dk/h. Concatenate outputs. Different heads learn different relationship types.
- Positional encoding: sinusoidal (original Transformer), learned (BERT), RoPE (modern LLMs). RoPE applies rotation matrix to Q and K, encoding relative position directly into the dot product.
- **Code it:** implement single-head self-attention in numpy. Feed in a small sequence, verify shapes.

---

### Day 11 (Thu) — Advanced DP, Backtracking

**Primary: DSA (4h)**
- DP on trees: diameter, max path sum, house robber on trees
- DP with bitmask: traveling salesman, assignment problem
- Backtracking: permutations, combinations, sudoku solver. Backtracking = DFS on the decision tree with pruning.
- **Leetcode (5 problems):** House Robber III (tree DP), N-Queens, Combination Sum, Palindrome Partitioning, Minimum Cost to Cut a Stick (interval DP)
- Pattern focus: **tree DP returns tuple from subtree**, **backtracking generates all valid configurations**

**Secondary: GenAI Systems (2h)**
- LLM serving architecture: tokenizer → embedding → transformer blocks → LM head → sampling
- KV-cache: during autoregressive decoding, cache K and V from previous tokens. Without cache: O(n²) per token. With cache: O(n) per token.
- Prefill vs decode: prefill is compute-bound (process whole prompt), decode is memory-bandwidth-bound (one token at a time, bottlenecked by loading model weights)
- Continuous batching (Orca): don't wait for all sequences in a batch to finish. When one finishes, slot in a new request. Maximizes GPU utilization.
- PagedAttention (vLLM): KV-cache allocated in non-contiguous blocks like virtual memory pages. Eliminates fragmentation, enables memory sharing across beams/parallel samples.

---

### Day 12 (Fri) — System Design Thinking + ML Pipeline Design

**Primary: ML Systems Design (4h)**
- Practice the framework: Problem → Metrics → Data → Features → Model → Training → Serving → Monitoring
- **Design exercise 1:** Design a recommendation system for YouTube
  - Candidate generation (two-tower model, approximate nearest neighbor) → ranking (deep model with features) → re-ranking (diversity, freshness, policy)
  - Metrics: engagement (watch time), satisfaction (surveys, likes), long-term retention
  - Cold start: content-based features for new items, demographic priors for new users
- **Design exercise 2:** Design a spam classifier for Gmail
  - Features: text (TF-IDF → BERT embeddings), sender reputation, link analysis, user feedback signals
  - Why not just use an LLM? Latency constraint — you need <100ms. So: lightweight model (distilled BERT or logistic regression on engineered features) with LLM as a teacher or for hard cases.
  - Data flywheel: user marks spam/not-spam → label propagation → retrain

**Secondary: Behavioral Prep (2h)**
- Write out 6 STAR stories. One page each, structured as:
  - **S:** 2 sentences max on context
  - **T:** what specifically was your responsibility
  - **A:** the detailed actions you took (this is 60% of the answer)
  - **R:** quantified outcome + what you learned
- Stories to cover: ambiguity navigation, technical disagreement, initiative, failure, helping others succeed, pushing back on a decision

---

### Day 13 (Sat) — ML Coding Marathon

**Primary: ML Coding (5h)** — simulate interview conditions

Implement each of these from scratch, timed (30-40 min each):
1. **Linear regression** with mini-batch SGD + L2 regularization (numpy only)
2. **Logistic regression** with binary cross-entropy + gradient descent (numpy only)
3. **Decision tree classifier** with Gini impurity splitting (pure Python + numpy)
4. **2-layer MLP** with ReLU, softmax output, cross-entropy loss, full backprop (numpy only)
5. **K-means** with K-means++ initialization (numpy only)

For each one:
- Handle edge cases (empty input, single class, non-convergence)
- Use vectorized operations (no loops over samples)
- Write clean, readable code with docstrings
- Test on a toy dataset

**Secondary: RLHF & Fine-tuning (1h)**
- The RLHF pipeline: SFT → Reward Model training → PPO optimization
- Reward model: trained on human preference pairs using Bradley-Terry model. P(response A > response B) = σ(r(A) - r(B))
- PPO: maximize reward while staying close to SFT policy (KL penalty). The KL term prevents reward hacking.
- DPO: bypass the reward model entirely. Directly optimize the policy from preference pairs. The insight: the optimal policy under the RLHF objective has a closed-form relationship to the reward, so you can rearrange and optimize directly. Simpler, more stable, fewer hyperparameters.

---

### Day 14 (Sun) — Rest

Review notes. Go over any problems you got wrong during the week. Light reading on Google AI blog posts — skim 3-4 recent posts to build conversational familiarity with what Google is working on.

---

## WEEK 3 — Sharpening & Simulation

This week is about timed practice, mock interviews, and filling gaps. No new topics unless you identify a critical gap. Focus on speed, clarity, and communication.

---

### Day 15 (Mon) — Timed DSA Practice (Full Simulation)

**Full simulation (4h):**
- Set a 45-minute timer. Pick 2 Leetcode problems (1 medium, 1 hard). Solve on a Google Doc or whiteboard, not an IDE. Talk out loud as you solve.
- After each session: review your solution, identify what slowed you down, write a cleaner version.
- Do this twice (2 sessions × 45 min = 1.5h solving + 1h review)
- Focus problems: areas you struggled with in Weeks 1-2

**Secondary: GenAI Depth (2h)**
- LoRA deep dive: ΔW = BA where B ∈ R^(d×r), A ∈ R^(r×k), r << min(d,k). Initialize A with random Gaussian, B with zeros (so ΔW starts at 0). Why it works: Aghajanyan et al. showed fine-tuning updates have low intrinsic dimensionality.
- QLoRA: NF4 quantization (4-bit, information-theoretically optimal for normal distributions), double quantization (quantize the quantization constants), paged optimizers (offload optimizer states to CPU when GPU OOMs).
- When to use SFT vs LoRA vs full fine-tuning: full FT for large distribution shifts with lots of data, LoRA for task adaptation with limited data/compute, SFT as the baseline supervised step before RLHF.

---

### Day 16 (Tue) — ML Domain Mock Interview

**ML Mock Interview Simulation (3h):**
- Have someone (or use a timer and answer to an empty chair) ask you these and respond verbally:
  1. "Explain the bias-variance tradeoff and how it influences model selection." (5 min)
  2. "Walk me through training a deep neural network. What can go wrong at each step?" (10 min)
  3. "You have a classification problem with 95% class imbalance. What do you do?" (10 min)
  4. "Explain how a Transformer works from scratch. Why does it outperform RNNs?" (10 min)
  5. "Design an ML system for detecting fraudulent transactions in real-time." (20 min)
- Record yourself if possible. Review for: clarity, structure, depth vs rambling, saying "I don't know" when appropriate.

**Secondary: Behavioral Polish (2h)**
- Practice 4 of your STAR stories out loud, timed to 3 minutes each
- For each: cut any setup that takes more than 20 seconds. The interviewer wants to hear what YOU did.
- Prepare for follow-ups: "What would you do differently?", "How did you measure success?", "What was the hardest part?"
- Google-specific: prepare for "Tell me about a time you had to make a decision without complete data" — this maps to their ambiguity tolerance value

**Evening: Google AI Blog (1h)**
- Read 3-4 recent posts from the Google AI Blog
- Note anything about: Gemini architecture, on-device ML, responsible AI, agents
- You don't need to memorize — just have conversational awareness

---

### Day 17 (Wed) — Timed ML Coding + DSA Weak Spots

**ML Coding Simulation (3h):**
- Timer: 45 minutes. Prompt: "Implement a multi-class neural network classifier from scratch using only numpy. Support configurable hidden layer sizes, learning rate, and regularization."
- After: review code quality, correctness, edge cases. Rewrite cleanly.
- Timer: 45 minutes. Prompt: "Implement gradient boosted decision trees for regression. Use MSE loss."
- This one is harder — the key is fitting each new tree to the negative gradient of the loss (which for MSE is just the residuals)

**DSA Weak Spots (2h):**
- Go back to Leetcode problems you failed or took too long on in Weeks 1-2
- Re-solve them from scratch without looking at your previous solution
- For each: identify the pattern, write a 1-sentence "pattern trigger" (e.g., "if the problem asks for contiguous subarray with sum = k → prefix sum + hash map")

**Evening: Data Flywheels & Data Quality (1h)**
- Data flywheel concept: deployment → user data → labeling → retraining → better model → more users
- Inter-annotator agreement: Cohen's kappa for 2 annotators, Fleiss' kappa for multiple. When disagreement is high, your labels are noisy → your model learns the average opinion, which may not be ideal. Strategies: adjudication, majority voting, learning from disagreement (soft labels).
- Data quality issues: label noise, selection bias, distribution shift between training and serving. Monitoring: track prediction confidence distributions over time, alert on drift.

---

### Day 18 (Thu) — Full Mock Interview Day

**Simulate the actual interview day (5h total):**

Block 1 — AI/ML Domain (45 min):
- Start broad: "Tell me about a project where you applied ML to solve a real problem."
- Go deep: interviewer follows up on architectural choices, tradeoffs, what you'd do differently
- Then: "Explain concept X from first principles" (pick randomly from: attention, backprop, gradient boosting, GANs, VAEs)

Block 2 — Googlyness & Leadership (45 min):
- "Tell me about a time you dealt with ambiguity on a project."
- "Describe a situation where you had to persuade someone who disagreed with you."
- "Tell me about a time you failed. What did you learn?"
- "How do you handle receiving critical feedback?"

45-min break.

Block 3 — DSA Coding (45 min):
- Pick 2 Leetcode problems (1 medium, 1 hard) you haven't seen before. Solve on Google Docs. Talk out loud. Time strictly.

Block 4 — ML Coding (45 min):
- "Implement logistic regression with L2 regularization and mini-batch SGD from scratch."
- Follow-up: "Now add early stopping based on validation loss."
- Follow-up: "What if the features are on very different scales? How does this affect gradient descent?"

**After each block:** write down what went well and what didn't. Identify the specific moments where you lost clarity or confidence.

---

### Day 19 (Fri) — Gap Filling & Refinement

**Based on Day 18, focus on your weakest areas (4h):**
- If DSA was weak: do 6 more targeted problems in your weak pattern
- If ML explanations were weak: practice explaining 5 concepts to yourself in 2 minutes each, recorded
- If ML coding was weak: re-implement the algorithms you struggled with, twice
- If behavioral was weak: restructure your stories, cut the fat, practice again

**GenAI / Industry Awareness (2h):**
- Review: what is Google's position in the LLM landscape? Gemini, TPU infrastructure, Vertex AI
- Open-source landscape: vLLM, llama.cpp, Hugging Face TGI — know what each does and why it matters
- Agents: tool use, function calling, ReAct pattern, multi-step reasoning. Where are current limitations? (Long-horizon planning, error recovery, cost)
- Product thinking: if Google asked you "where should we apply ML to improve Google Maps?", have 2-3 ideas ready. Think about what data is available, what model is appropriate, what the user impact is.

---

### Day 20 (Sat) — Final Sharpening

**Morning: Speed DSA Round (2h)**
- 4 problems, 15 minutes each. Medium difficulty. Focus on clean code and clear communication, not just getting the answer.
- Pattern mix: 1 hash/array, 1 tree/graph, 1 DP, 1 binary search or heap

**Midday: ML Concept Rapid Fire (2h)**
- Set a timer for 3 minutes per concept. Explain each clearly and concisely:
  - Backpropagation, vanishing gradients, batch normalization
  - Attention mechanism, positional encoding, KV-cache
  - LoRA, RLHF, DPO
  - Bias-variance tradeoff, regularization, cross-validation
  - Precision/recall/F1, ROC-AUC, calibration
  - Data flywheel, distribution shift, A/B testing

**Afternoon: Review All Notes (2h)**
- Go through every note you've taken over 3 weeks
- Flag anything you're still shaky on — do one final pass on those topics
- Make sure your STAR stories are crisp and rehearsed

**Evening: Logistics & Mental Prep**
- Confirm interview time, links, setup
- Prepare your coding environment (if virtual: test screen share, have a clean IDE ready)
- Lay out everything you need. Get good sleep.

---

### Day 21 (Sun) — Pre-Interview Rest

**Do almost nothing technical.** Light walk through your notes if you feel compelled, but mostly rest. Exercise, eat well, sleep 8+ hours. Your performance tomorrow depends more on being rested and sharp than on cramming one more algorithm.

The one thing to do: **re-read your STAR stories once**, slowly. That's it.

---

## Quick Reference: Pattern Cheatsheet for DSA

| Pattern | Trigger | Key Data Structure |
|---|---|---|
| Two Pointers | Sorted array, pair finding | Array |
| Sliding Window | Contiguous subarray/substring with constraint | Array/String + Hash |
| Binary Search on Answer | "Minimum X such that..." | Sorted search space |
| Hash Map | Need O(1) lookup to avoid nested loop | Hash Map |
| Monotonic Stack | Next greater/smaller element | Stack |
| BFS | Shortest path (unweighted), level-order | Queue |
| DFS | Exhaustive search, connectivity, cycle detection | Stack/Recursion |
| Topological Sort | Dependencies, ordering | Graph + Queue/DFS |
| Union-Find | Dynamic connectivity, grouping | Disjoint Set |
| Heap | K-th element, streaming min/max, merge sorted | Min/Max Heap |
| DP | Optimal substructure + overlapping subproblems | Table/Memo |
| Trie | Prefix matching, autocomplete | Trie |
| Backtracking | Generate all valid configurations | Recursion + Pruning |

---

## Quick Reference: ML Concepts to Explain in ≤ 2 Minutes

1. **Bias-Variance Tradeoff** → decomposition of expected error, regularization as the knob
2. **Backpropagation** → chain rule applied recursively, computational graph, forward then backward
3. **Gradient Descent Variants** → SGD → Momentum → Adam, and why Adam works well in practice
4. **CNNs** → local connectivity + weight sharing → translation equivariance, hierarchical features
5. **Transformers** → self-attention as soft lookup, scaling, multi-head, positional encoding
6. **Overfitting Remedies** → regularization, dropout, data augmentation, early stopping, ensembles
7. **RLHF** → SFT → reward model → PPO with KL constraint → DPO as simplification
8. **LoRA** → low-rank weight updates, freezing base, intrinsic dimensionality argument
9. **KV-Cache** → cache K,V from previous tokens, prefill vs decode, memory bandwidth bottleneck
10. **Data Flywheel** → deploy → collect user signals → label → retrain → deploy better model

---

*Good luck. You've prepared systematically. Trust the process and communicate clearly.*
