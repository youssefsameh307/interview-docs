# Google Round 1 — 2-Week Preparation Plan (v2)

## Your Two Interviews
1. **AI/ML Domain Specific** (45 min) — fundamentals + drill-down + live coding (assume 100%)
2. **Googlyness & Leadership** (45 min) — behavioral STAR stories

## Official Topic Matrix (from Google's prep page)

| Fundamental ML | Common Algorithms | Deep Learning | Specializations |
|---|---|---|---|
| Supervised/unsupervised | Linear/logistic regression | CNNs | Applied ML |
| Bias-variance tradeoff | Decision trees | RNNs | CV / image & video |
| Overfitting | SVMs | | NLP |
| | | | GenAI |
| | | | Recommendations/ranking |
| | | | Reinforcement learning |
| | | | Speech & audio |

**Your relevant specializations** (based on your background): CV, GenAI, Applied ML, NLP (through RAG work)

## Time Budget
- **~6–7 hours/day**
- **Split: 75% ML Domain / 25% Behavioral** in Week 1, shifting to **60/40** in Week 2
- **Daily ML coding practice: minimum 1 hour** — every single day, no exceptions
- Every day ends with 20-min cheat sheet updates

## Daily Structure

| Block | Time | Activity |
|---|---|---|
| Morning | 9:00–12:00 | ML theory deep dive (concepts + math + "why" chains) |
| Lunch | 12:00–13:00 | Break |
| Afternoon | 13:00–14:30 | ML coding from scratch (timed, no references) |
| Break | 14:30–15:00 | Walk / rest |
| Late Afternoon | 15:00–16:30 | Continued theory OR project narrative prep |
| Evening | 16:30–17:30 | Behavioral prep |
| Close | 17:30–18:00 | Cheat sheet updates + review |

---

## WEEK 1 — Foundations + Daily Coding

---

### Day 1: Supervised Learning Core + First Coding Session

**Theory (3h)**

- **Linear Regression from first principles**
  - Derive the MSE loss, compute its gradient w.r.t. weights
  - Normal equation: w = (X^T X)^{-1} X^T y — when does this break? (singular X^T X, multicollinearity)
  - Why gradient descent when we have a closed form? (n >> features is fine, but features >> n or massive n makes normal equation O(n³) infeasible)
  - Regularization connection: Ridge adds λI to X^T X, making it always invertible

- **Logistic Regression**
  - Start from: "we want to model P(y=1|x)" → sigmoid as the link function
  - Derive cross-entropy loss from maximum likelihood: log P(Y|X;w) → negative log-likelihood → cross-entropy
  - Why no closed-form solution? (non-linear sigmoid inside the log makes the Hessian data-dependent)
  - Decision boundary: why it's a hyperplane in feature space (w^T x + b = 0 defines the boundary)
  - Multi-class extension: softmax regression, one-vs-all, one-vs-one

- **Regularization Deep Dive**
  - L2 (Ridge): adds ||w||² to loss → gradient gets +2λw → weights shrink uniformly
  - L1 (Lasso): adds ||w||₁ → subdifferential at 0 allows weights to become exactly zero → sparsity
  - Geometric intuition: L1 constraint is a diamond (corners touch axes), L2 is a circle (no corners)
  - Elastic net: when to use (correlated features where L1 arbitrarily picks one)
  - **Trap**: regularization interacts with feature scaling. Unscaled features get penalized based on magnitude, not importance

**ML Coding (1.5h) — timed, no references**
1. **Linear regression with gradient descent** (20 min)
   - Initialize weights, loop: compute predictions, compute MSE gradient, update
   - Edge cases: what if learning rate is too large? (divergence)
2. **Logistic regression** (25 min)
   - Sigmoid, binary cross-entropy loss, gradient computation, update loop
   - Handle numerical stability: clip sigmoid input or use log-sum-exp trick
3. **Add L2 regularization to logistic regression** (10 min)
   - One-line change to the gradient — but understand WHY it's one line

**Behavioral (1h)**
- List 6–8 significant professional experiences from BMW, nebumind, thesis, Bundeswehr
- For each, write a one-sentence: situation, your role, the conflict/challenge, outcome

---

### Day 2: Classification Algorithms + Evaluation

**Theory (3h)**

- **SVMs**
  - Maximum margin classifier: maximize 2/||w|| subject to y_i(w^T x_i + b) ≥ 1
  - Support vectors: only the points ON the margin matter — everything else could be deleted
  - Kernel trick: compute φ(x_i)^T φ(x_j) without ever computing φ explicitly. K(x_i, x_j) = φ(x_i)^T φ(x_j)
  - RBF kernel: K(x,y) = exp(-γ||x-y||²). As γ→∞, each point gets its own neighborhood → overfitting. As γ→0, everything looks the same → underfitting
  - When SVMs beat neural nets: small data, high-dimensional (text), clear margin exists
  - When they lose: massive data, complex feature interactions, need probability outputs (SVM gives decisions, not calibrated probabilities without Platt scaling)

- **Evaluation Metrics**
  - Precision = TP/(TP+FP), Recall = TP/(TP+FN) — precision cares about false alarms, recall cares about misses
  - F1 = harmonic mean — why harmonic mean? (penalizes imbalance between P and R more than arithmetic mean)
  - ROC-AUC: threshold-invariant, but misleading under heavy class imbalance (use PR-AUC instead)
  - Calibration: does P(y=1|model says 0.7) ≈ 0.7? Most models aren't calibrated. Platt scaling, isotonic regression
  - Business-driven metric selection: cost of FP vs FN determines which metric matters

- **Data Leakage & Pipeline Integrity**
  - The "missing values" trap: split FIRST, compute statistics on train only, apply to both
  - Feature leakage: using future information (tomorrow's stock price as a feature for today's prediction)
  - Target leakage: feature that is a proxy for the label (e.g., "treatment outcome" as feature when predicting "will patient receive treatment")
  - Cross-validation leakage: preprocessing must happen INSIDE each fold, not before splitting

**ML Coding (1.5h)**
1. **KNN classifier** (20 min)
   - Compute distances, sort, majority vote. Handle ties
   - Discuss: what distance metric? Euclidean fails in high dimensions (curse of dimensionality)
2. **Evaluation metrics from scratch** (20 min)
   - Given y_true and y_pred, compute confusion matrix, precision, recall, F1
   - Extend to macro/micro averaging for multi-class
3. **Naive Bayes classifier** (25 min)
   - Compute class priors, feature likelihoods (assume Gaussian), predict using Bayes' theorem
   - Handle zero-frequency with Laplace smoothing

**Behavioral (1h)**
- Draft STAR stories for: **leadership under ambiguity**, **technical disagreement**, **failure and learning**
- BMW CAIP multi-agent architecture decisions → leadership/disagreement
- Thesis variance reduction approach that didn't work initially → failure/learning

---

### Day 3: Trees, Ensembles & Bias-Variance

**Theory (3h)**

- **Decision Trees**
  - Splitting criteria: Information Gain (entropy-based), Gini impurity
  - Entropy: H = -Σ p_i log(p_i). Information Gain = H(parent) - Σ(n_k/n)H(child_k)
  - Gini: 1 - Σ p_i². Computationally cheaper, usually gives similar results
  - Continuous features: sort values, test each midpoint as split threshold → O(n log n) per feature
  - Overfitting: decision trees overfit aggressively without constraints. Pruning (pre: max_depth, min_samples; post: cost-complexity α)

- **Ensembles**
  - **Bagging / Random Forests**: train B trees on bootstrap samples, average predictions
    - Why it works: Var(average of B correlated estimators) = ρσ² + (1-ρ)σ²/B. Reducing correlation ρ (via feature subsampling) matters more than increasing B
    - Feature subsampling: sqrt(p) for classification, p/3 for regression
    - Out-of-bag estimation: each sample is left out of ~37% of trees → free validation
  - **Boosting**: sequential, each tree fits the residual errors of the ensemble so far
    - AdaBoost: reweight misclassified samples
    - Gradient Boosting: fit trees to negative gradient of the loss
    - XGBoost innovations: regularized objective, histogram binning, leaf-wise growth, handling sparse data natively
  - Bagging reduces variance, boosting reduces bias — know WHY, not just THAT

- **Bias-Variance Tradeoff**
  - Decomposition: E[(y - f̂(x))²] = Bias(f̂)² + Var(f̂) + σ² (irreducible noise)
  - Bias: error from simplifying assumptions (underfitting). Linear model on non-linear data
  - Variance: sensitivity to training set fluctuations (overfitting). Deep tree on small data
  - Model complexity dial: more complexity → less bias, more variance
  - **Connect to your thesis**: Monte Carlo estimators in rendering have bias-variance tradeoffs too — your radiance cache trades bias (approximation error) for variance reduction

**ML Coding (1.5h)**
1. **Decision tree classifier** (35 min)
   - Recursive splitting: compute information gain for each feature, pick best, split, recurse
   - Stop conditions: max depth, min samples, pure node
   - Predict: traverse tree for each input
2. **Random forest** (20 min) — bootstrap sampling + feature subsampling + majority vote over trees
   - Reuse your decision tree implementation

**Behavioral (1h)**
- Draft STAR stories for: **collaboration across teams**, **taking ownership of something broken**
- IEEE paper co-authorship and collaboration → cross-team collaboration
- nebumind anomaly detection system in production → ownership

---

### Day 4: Deep Learning Fundamentals

**Theory (3h)**

- **Neural Network Mechanics**
  - Forward pass: z = Wx + b, a = σ(z), feed to next layer
  - Activation functions and their gradients:
    - Sigmoid: σ(z) = 1/(1+e^{-z}), gradient: σ(z)(1-σ(z)) → saturates → vanishing gradients
    - ReLU: max(0,z), gradient: 1 if z>0, 0 otherwise → dying ReLU problem
    - GELU, Swish: smooth approximations of ReLU used in transformers
  - Weight initialization: Xavier (sigmoid/tanh), He (ReLU) — why initialization matters (too small → signal dies, too large → explodes)

- **Backpropagation**
  - It's just the chain rule on a computational graph
  - Derive backprop for a 2-layer MLP with cross-entropy loss, step by step
  - ∂L/∂W2 = ∂L/∂ŷ · ∂ŷ/∂z2 · ∂z2/∂W2 — write out each term
  - **Connect to your thesis**: your differentiable renderer backprops through the rendering equation. Same principle, different compute graph
  - Vanishing gradients: sigmoid chains multiply values < 0.25 repeatedly
  - Solutions: ReLU, residual connections (gradient has additive path), batch norm, gradient clipping

- **Optimizers**
  - SGD: w ← w - η∇L. Noisy but that's actually good (implicit regularization)
  - Momentum: accumulate past gradients → faster convergence in ravines
  - RMSProp: divide by running average of squared gradients → adaptive per-parameter learning rate
  - Adam: momentum + RMSProp + bias correction. Default choice for most problems
  - Learning rate schedules: warmup (prevent early divergence), cosine annealing, step decay
  - **Drill**: "Explain Adam in one sentence" → "It maintains exponential moving averages of the gradient (first moment) and squared gradient (second moment), uses them to adapt the learning rate per parameter, and applies bias correction because the moving averages are initialized at zero."

**ML Coding (1.5h)**
1. **2-layer MLP from scratch** (40 min)
   - Forward pass: input → linear → ReLU → linear → softmax
   - Loss: cross-entropy
   - Backward pass: derive and implement gradients for each layer
   - Train on a simple dataset (XOR or similar)
2. **SGD with momentum from scratch** (15 min)
   - Maintain velocity vector, update rule: v = βv + η∇L, w = w - v
3. **Softmax + cross-entropy** (15 min)
   - Implement softmax with numerical stability (subtract max)
   - Implement cross-entropy, show the gradient simplifies to (ŷ - y)

**Behavioral (1h)**
- Draft STAR stories for: **navigating ambiguity**, **learning something quickly**
- Thesis topic pivot or BMW onboarding into Ray/K8s → learning quickly

---

### Day 5: CNNs + Computer Vision Specialization

**Theory (3h)**

This is YOUR specialization. The interviewer will likely probe deeply here.

- **Convolution Operation**
  - What it computes: sliding dot product between kernel and local patch
  - Parameter sharing: same kernel everywhere → translation equivariance
  - Output size: (W - K + 2P)/S + 1
  - 1x1 convolutions: channel-wise mixing, dimensionality reduction (used in Inception, ResNet bottlenecks)

- **CNN Architectures Evolution**
  - LeNet → AlexNet (ReLU, dropout, GPU) → VGG (depth with 3x3) → GoogLeNet/Inception (parallel filters) → ResNet (skip connections)
  - ResNet insight: skip connections create identity shortcut → gradient flows directly → can train 100+ layers
  - Why deeper isn't always better without skip connections: degradation problem (not just overfitting — training error also increases)

- **Computer Vision Concepts** (your edge — go deep)
  - Object detection pipeline: backbone → feature pyramid → region proposals → classification + regression
  - IoU (Intersection over Union): how to evaluate detection quality
  - NMS (Non-Maximum Suppression): suppress overlapping boxes, keep highest confidence
  - Anchor-based (Faster R-CNN) vs anchor-free (FCOS, CenterNet) detection
  - Semantic segmentation vs instance segmentation vs panoptic
  - Transfer learning for CV: ImageNet pretraining, fine-tuning strategies (freeze early layers, unfreeze gradually)
  - **Connect to your thesis**: inverse rendering is the reverse of the CV pipeline — you go from images back to scene parameters. This gives you unique intuition about what CNNs learn to extract

- **Data augmentation**: random crops, flips, color jitter, mixup, cutout — why they work (expand the effective dataset, regularize)

**ML Coding (1.5h)**
1. **2D convolution from scratch** (25 min)
   - Nested loops: for each position, extract patch, dot product with kernel
   - Handle padding and stride
2. **IoU computation** (10 min)
   - Given two bounding boxes [x1,y1,x2,y2], compute intersection area / union area
3. **Non-Maximum Suppression** (25 min)
   - Sort boxes by confidence, iterate: keep highest, remove all with IoU > threshold, repeat
4. **Max pooling from scratch** (10 min)

**Behavioral (1h)**
- Review and tighten all 5 stories so far
- Practice one story out loud, timed (target: 90 seconds)
- Record and listen back for filler words, vague statements

---

### Day 6: RNNs, Transformers & GenAI Specialization

**Theory (3h)**

- **RNNs & LSTMs** (1h)
  - Vanilla RNN: h_t = tanh(W_h h_{t-1} + W_x x_t + b). Gradient through time: product of Jacobians → vanishes or explodes
  - LSTM: forget gate (what to discard), input gate (what to add), output gate (what to expose)
  - Cell state as a "conveyor belt" — additive updates preserve gradient flow
  - When RNNs still matter: online/streaming inference, tiny models on edge

- **Transformers & Attention** (1h)
  - Self-attention: Q, K, V = linear projections of input. Attention(Q,K,V) = softmax(QK^T/√d_k)V
  - Why √d_k? Without it, dot products grow with dimension, softmax saturates, gradients vanish
  - Multi-head attention: multiple parallel attention patterns, concatenated
  - Positional encoding: sinusoidal or learned — needed because attention is permutation-invariant
  - Transformer block: multi-head attention → add & norm → FFN → add & norm
  - Encoder (bidirectional) vs decoder (causal masking) vs encoder-decoder

- **GenAI Specialization** (1h) — YOUR production experience
  - Fine-tuning spectrum: full fine-tuning → LoRA/QLoRA → prompt tuning → in-context learning
  - LoRA: low-rank adapters. W' = W + BA where B∈R^{d×r}, A∈R^{r×d}, r << d. Why it works: weight updates during fine-tuning are empirically low-rank
  - RLHF: reward model trained on human preferences → PPO to optimize policy against reward model. Alternative: DPO (direct preference optimization, skips the reward model)
  - RAG: retrieve relevant context → prepend to prompt → generate. Your BMW work is directly relevant
    - Retrieval quality matters more than generation quality in most RAG systems
    - Chunking strategies, embedding models, reranking
    - GraphRAG: knowledge graph + retrieval — you built this
  - Serving & inference: KV cache, batching strategies, speculative decoding, quantization (INT8, INT4)
  - Evaluation: perplexity, BLEU/ROUGE (and why they're flawed), human evaluation, LLM-as-judge
  - Hallucination: causes (training data noise, exposure bias, retrieval failure) and mitigations (grounding, retrieval, constrained decoding)

**ML Coding (1.5h)**
1. **Self-attention mechanism** (30 min)
   - Input: sequence of embeddings [batch, seq_len, d_model]
   - Compute Q, K, V projections
   - Compute attention weights: softmax(QK^T / √d_k)
   - Compute output: weights @ V
   - This is the single most likely coding question for someone with your GenAI background
2. **Positional encoding** (15 min)
   - Sinusoidal: PE(pos, 2i) = sin(pos / 10000^{2i/d}), PE(pos, 2i+1) = cos(...)
3. **Beam search** (25 min)
   - At each step, keep top-k candidates, expand each, prune back to top-k
   - Handle end-of-sequence tokens, length normalization

**Behavioral (1h)**
- Draft final story: **a time you drove impact on a product/system**
- Your BMW RAG pipeline or nebumind anomaly detection production impact
- Practice your "tell me about yourself" — 60 seconds, highlights thesis + nebumind + BMW arc

---

### Day 7: Reinforcement Learning + Recommendations + Week 1 Coding Sprint

**Theory (2.5h)**

- **Reinforcement Learning** (1.5h) — missing from v1 of the plan
  - MDP framework: states S, actions A, transition P(s'|s,a), reward R(s,a), discount γ
  - Value function V(s) = E[Σ γ^t r_t | s_0 = s] — expected cumulative discounted reward from state s
  - Q-function Q(s,a) = E[Σ γ^t r_t | s_0 = s, a_0 = a] — expected return from taking action a in state s
  - Bellman equation: Q(s,a) = R(s,a) + γ Σ P(s'|s,a) max_{a'} Q(s',a')
  - Policy-based (REINFORCE, PPO) vs value-based (Q-learning, DQN) vs actor-critic
  - Exploration vs exploitation: ε-greedy, UCB, Thompson sampling
  - RLHF connection: the language model is the policy, the reward model provides R, PPO optimizes the policy — this should click naturally given your GenAI work
  - **Don't need to go deep**: you're unlikely to be asked to implement PPO. But you MUST be able to explain the MDP framework, Bellman equation, and the policy/value distinction clearly

- **Recommendations & Ranking** (1h) — also missing from v1
  - Collaborative filtering: user-item matrix, matrix factorization (SVD), missing entry prediction
  - Content-based filtering: item features → similarity to user's history
  - Two-tower model: user encoder + item encoder → dot product similarity → retrieval at scale
  - Learning-to-rank: pointwise (regression), pairwise (compare pairs), listwise (optimize ranking metric directly)
  - Cold-start problem: new users/items have no interactions → content features or exploration
  - Evaluation: precision@k, recall@k, NDCG, MAP
  - **Google context**: YouTube recommendations, Google Search ranking, Play Store — these are Google's core ML products

**ML Coding Sprint (3h) — timed, no references**
1. **Q-learning on a simple grid world** (30 min)
   - Initialize Q-table, ε-greedy action selection, Bellman update
2. **Matrix factorization for collaborative filtering** (25 min)
   - Given sparse user-item ratings matrix, factorize into U and V using gradient descent on observed entries
3. **Re-implement your top 5 algorithms from scratch** (remaining time)
   - Logistic regression, K-Means, 2-layer MLP with backprop, self-attention, decision tree
   - Each should take ≤ 20 minutes now. If any takes longer, that's your weak point

**Week 1 Review (1h)**
- Review your cheat sheet end-to-end
- Identify your 3 weakest topics — these become Day 8-9 priorities
- List every "why" question you couldn't answer fluently

**Behavioral (30 min)**
- Finalize your story bank: 6 stories covering leadership, failure, conflict, ambiguity, collaboration, impact

---

## WEEK 2 — Deepen, Drill, Simulate

---

### Day 8: Weak Spots + Advanced Topics

**Targeted Gap Filling (3h)**
- Whatever your Week 1 review identified as weak — spend the morning here
- Common gaps for your profile (predictions):
  - SVM math beyond intuition (dual formulation, KKT conditions) — not likely to be asked in full, but "why do only support vectors matter?" should be crisp
  - Probability foundations: Bayes' theorem, MLE vs MAP, conjugate priors
  - RL details if Day 7 felt shaky

**Advanced Topics That Differentiate (2h)**
- **Batch Normalization**: what it normalizes (per-feature across batch), why it helps (reduces internal covariate shift — though this explanation is debated), inference mode (use running statistics)
- **Dropout**: training (randomly zero activations with probability p), inference (scale by p or use inverted dropout). Why it works: ensemble interpretation, prevents co-adaptation
- **Attention variants**: cross-attention (decoder attends to encoder), causal masking (decoder can't see future tokens), relative positional encoding
- **Knowledge distillation**: train small model to mimic large model's soft outputs. Temperature scaling in softmax
- **Quantization**: post-training quantization vs quantization-aware training. INT8, INT4, why it works (weights are often nearly normally distributed, can be discretized with small error)

**ML Coding (1.5h)**
1. **Batch normalization forward + backward** (25 min)
   - Forward: normalize, scale, shift. Track running mean/var
   - Backward: derive the gradient (it's tricky because mean and var depend on all inputs)
2. **Dropout layer** (10 min)
   - Training: generate mask, apply, scale
   - Inference: identity (if using inverted dropout)
3. **K-fold cross-validation** (20 min)
   - Split data into K folds, train K models, average performance
   - Critical: any preprocessing (imputation, scaling) must happen INSIDE each fold

**Behavioral (1h)**
- Research Google's "Ten things we know to be true" and their AI Principles
- Map your stories to specific Google values
- Practice "tell me about yourself" one more time

---

### Day 9: Production ML + Project Deep Dive Prep

**Theory (2h)**

- **ML in Production**
  - Data drift: covariate shift (input distribution changes), concept drift (P(y|x) changes), label drift
  - Monitoring: track prediction distributions, feature distributions, model performance on fresh labeled data
  - A/B testing: statistical significance, sample size calculation, guardrail metrics
  - Feature stores: why they exist (consistency between training and serving)
  - Model versioning, shadow deployment, canary rollouts

- **Debugging Models — Systematic Framework** (1h)
  1. **Data**: is it correct? Are labels noisy? Is there leakage? Has the distribution shifted?
  2. **Features**: are features computed correctly at serving time? Any train/serve skew?
  3. **Model**: can it overfit a tiny batch? (if not → bug). Learning curves: train loss not decreasing → underfitting; val loss diverging from train → overfitting
  4. **Hyperparameters**: learning rate too high (diverges) or too low (stuck)? Regularization too strong?
  5. **Infrastructure**: numerical issues (NaN/Inf), data pipeline bugs, version mismatches

**Project Narrative Preparation (2.5h)** — prepare for "tell me about a project" + 3 levels of why

- **BMW CAIP — RAG/GraphRAG pipeline**
  - What problem were you solving? (internal knowledge retrieval for BMW)
  - Why RAG over fine-tuning? (constantly changing knowledge base, need citation/provenance, lower cost)
  - Why GraphRAG specifically? What did the graph structure capture that flat retrieval missed?
  - How did you evaluate retrieval quality? What metrics?
  - Multi-agent orchestration on Ray: why Ray over alternatives? How did you handle agent failures?
  - The IEEE paper: what was the core contribution? What would you change?
  - Scale: how many users/queries? What were the latency constraints?

- **Thesis — Variance Reduction for Inverse Path Tracing**
  - Frame it as ML: you're using gradient-based optimization to minimize a reconstruction loss between rendered and target images
  - The differentiable renderer is the "model" — its parameters are scene properties (geometry, materials, lighting)
  - VSLF + SH cache = learned function approximation for radiance → analogous to a neural network approximating a function
  - Variance reduction in gradient estimates → directly connects to why batch size, learning rate, and optimizer choice matter in neural network training
  - 1.48 dB PSNR improvement = what does this mean practically? (visually noticeable quality improvement in reconstructed scenes)

- **nebumind — Time-Series Anomaly Detection**
  - Algorithm choice and why
  - Handling absence of labeled anomalies (unsupervised/semi-supervised approach)
  - Production deployment on BMW manufacturing parts
  - What was the business impact?

**ML Coding (1h)**
1. **Gradient descent with early stopping** (20 min)
   - Track validation loss, stop when it hasn't improved for N epochs
   - Save best model weights
2. **Data preprocessing pipeline** (25 min)
   - Split → impute (fit on train) → scale (fit on train) → transform both
   - The complete pipeline that avoids all leakage traps

**Behavioral (1h)**
- Practice the "disagreement" and "failure" stories with a friend if possible
- If no partner, record yourself and listen back critically

---

### Day 10: Mock ML Domain Interview #1

**Full Simulation (2h)**

- **Setup**: 45-minute timer, blank Python file (no IDE autocomplete), no references, no browser
- **Simulate realistic format**: concept discussion (15 min) → coding (25 min) → wrap-up (5 min)
- **Mock flow option A** (fundamentals-heavy):
  1. "Explain the bias-variance tradeoff" → "Give me a concrete example" → "How does regularization address it?" → "Derive the L2 gradient penalty" → "When would L1 be better?"
  2. Code: "Implement logistic regression with mini-batch SGD and L2 regularization. Train it, show me the loss decreasing"
  3. Follow-up: "Now make it multi-class"
- **Mock flow option B** (specialization-heavy):
  1. "Walk me through how a convolutional neural network processes an image" → "What's the receptive field?" → "How do skip connections help?" → "You worked on differentiable rendering — how does backprop through a renderer relate to backprop through a CNN?"
  2. Code: "Implement the self-attention mechanism. Given queries, keys, values as numpy arrays, compute the attention output"
  3. Follow-up: "Add causal masking for decoder-style attention"

**Post-Mock Analysis (1h)**
- Where did you hesitate in explanations? Those are knowledge gaps
- Where did you get stuck in code? Those are implementation gaps
- Did you finish the coding in time? If not, practice speed
- Did you talk through your approach or code silently?

**Second Practice Session (2h)**
- Take whichever mock flow you DIDN'T do above and run it
- Or if you have a peer: live mock with them asking random ML questions + a coding task

**Behavioral (1.5h)**
- Full 45-minute behavioral mock: 4–5 random questions, STAR format
- Focus on: conciseness (90 seconds per answer), specificity (numbers, outcomes), honesty about failures

---

### Day 11: Trap Questions + Edge Cases

**Trap Question Deep Practice (3h)**

For each question below: formulate your answer, then think about what the follow-up "trap" is:

1. **"You have a dataset with 15% missing values. How do you handle them?"**
   - Trap: computing statistics before splitting → data leakage
   - Also: missing values might be informative (MNAR — missingness carries signal)

2. **"Your model has 99% accuracy on a binary classification task. Is it good?"**
   - Trap: 99% class imbalance → model just predicts majority class
   - Follow: what metric would you use instead? → depends on business cost of FP vs FN

3. **"Should you always use deep learning?"**
   - Trap: saying yes. Tabular data → gradient boosting often wins. Small data → simpler models. Interpretability requirements → linear models or trees. Latency constraints → smaller is better

4. **"Explain overfitting and how to prevent it"**
   - Basic answer gets you nowhere. Go deeper: overfitting = model has memorized training data noise, doesn't generalize
   - Prevention toolbox: regularization (L1/L2/dropout/early stopping), data augmentation, ensembling, simpler architecture, more data
   - Trap follow-up: "You've applied all of these and your model still overfits. What now?" → look at your data (label noise, duplicates between train/test, data leakage)

5. **"You're building a recommendation system for a new product with no user data. What do you do?"**
   - Cold-start problem → content-based features initially, bandits for exploration, transition to collaborative filtering as data accumulates

6. **"Your model works great in validation but fails in production. Why?"**
   - Train/serve skew, data drift, feature pipeline bugs, different user populations, latency causing timeouts
   - Trap: only saying "overfitting" — this is NOT about overfitting, it's about deployment issues

7. **"You fine-tuned an LLM and it's hallucinating. How do you debug?"**
   - Directly relevant to your work. Distinguish: retrieval failure (RAG didn't find relevant context) vs generation failure (model ignores context) vs training data issues (fine-tuning data contained errors)
   - Mitigation: constrained decoding, retrieval evaluation, human evaluation pipeline, confidence calibration

8. **"Explain the difference between bagging and boosting. When would you choose each?"**
   - Don't just describe — explain the mechanism: bagging reduces variance (averaging decorrelated models), boosting reduces bias (sequentially fixing errors)
   - Choose bagging when: high-variance model (deep trees), parallel training needed
   - Choose boosting when: high-bias model needs correction, sequential training is acceptable, tabular data with complex patterns

**ML Coding Under Pressure (2h)**
- Pick 4 algorithms you haven't coded in the last 2 days
- 20 minutes each, strict timer, no references
- After each: review for bugs and edge cases
- Suggested set: PCA, K-Means, attention mechanism, Naive Bayes

**Behavioral (1.5h)**
- Practice unexpected questions: "Tell me about a time you had to give someone difficult feedback", "Describe a decision you regret"
- Your gaming group conflict experience could be relevant for the feedback question — but reframe in professional context

---

### Day 12: Mock Interview #2 + Speed Drilling

**Full Mock Simulation #2 (2h)**

This time, make it harder than you expect the real interview to be:

- **Format**: 45 min, concept drill (10 min) → open-ended ML problem (10 min) → live coding (20 min) → Q&A (5 min)
- **Mock flow**:
  1. "What is RLHF and why do we need it?" → "What are the failure modes?" → "How does DPO differ?" → "When would you prefer DPO over PPO?"
  2. "You're building a system to detect defective products on a manufacturing line using camera images. Walk me through your approach" (connects to both your CV knowledge and nebumind experience)
  3. Code: "Implement K-Means clustering from scratch with K-Means++ initialization. Then implement a function that finds the optimal K using the elbow method"

**Speed Coding Drill (2h)**
- The goal: bring every core algorithm implementation under 15 minutes
- Rapid-fire, 15 min each:
  1. Logistic regression with gradient descent
  2. Self-attention
  3. K-Means
  4. Decision tree (simplified: binary features)
  5. 2-layer MLP forward + backward
  6. NMS
  7. IoU
  8. Softmax + cross-entropy
- Track which ones you finish in time and which you don't

**Behavioral (1.5h)**
- Final behavioral mock with a friend/peer if possible
- Run through all 6 stories once, timed
- Prepare for the curveball: "What questions do you have for me?" — have 3 thoughtful questions ready about the team, the ML stack, and the problem space

---

### Day 13: Google-Specific Context + Final Gaps

**Google AI Context (2h)**
- Read 3–4 recent Google AI Blog posts relevant to the role
- Understand Google's ML ecosystem: TensorFlow, JAX, TPUs, Vertex AI, Gemini
- JAX vs PyTorch tradeoffs — you explored JAX for fine-tuning, this is directly useful
  - JAX: functional, JIT compilation, native TPU support, vmap for batching, used internally at Google/DeepMind
  - PyTorch: imperative, easier debugging, larger community, dominant in research
- Think about "Google scale" implications: distributed training, data parallelism vs model parallelism, serving latency requirements at billions of queries

**Final Topic Review (2.5h)**
- Speed-run every concept on your cheat sheet: explain each in 30 seconds out loud
- For any concept where you stumble, spend 10 minutes drilling
- Priority: the "why" chain for each concept should go at least 3 levels deep

**ML Coding — Confidence Check (1h)**
- Pick your 3 weakest implementations from yesterday's speed drill
- Do them again, clean, under time pressure
- Verify: can you explain every line of your code to an interviewer?

**Behavioral (1h)**
- Final polish: "tell me about yourself" (60 sec), top 3 stories (90 sec each)
- Prepare for: "Why Google?" — connect to scale, impact, the ML problems only Google has (billions of users, multimodal models, TPU ecosystem, etc.)

---

### Day 14: Final Review + Rest

**Morning: Comprehensive Review (2.5h)**

- Read through your entire cheat sheet
- For each concept, one "explain in 30 seconds" pass
- For each algorithm, one "could I code this from scratch right now?" gut check
- Review your project narratives: BMW, thesis, nebumind — each with 3 levels of depth
- Review your behavioral stories: 6 stories, each under 90 seconds

**Midday: Light Confidence Mock (1h)**
- 10-min concept rapid-fire (random topics, explain aloud)
- 15-min code implementation (one algorithm, from scratch)
- 10-min behavioral (one story, STAR)
- This is NOT for learning new things. It's for confidence

**Afternoon: Rest & Logistics**
- **Stop studying by 2 PM**
- Confirm: interview time (check timezone carefully), Google Meet link, equipment (camera, mic, stable internet)
- Prepare your coding environment: what will you code in? Google Doc? Shared document? Confirm with recruiter
- Light exercise, good meal, good sleep
- No cramming the night before

---

## Quick Reference: ML Coding Implementations

### Tier 1 — Must be automatic (< 15 min, no references)
| Algorithm | Key Trap | Lines |
|---|---|---|
| Linear regression (GD) | Feature scaling, learning rate | ~15 |
| Logistic regression (GD) | Numerical stability: log(0), sigmoid overflow | ~20 |
| K-Means + K-Means++ | Init sensitivity, convergence guarantee | ~25 |
| KNN | Curse of dimensionality, distance metric choice | ~15 |
| Decision tree (info gain) | Overfitting without depth limit | ~40 |
| 2-layer MLP + backprop | Shape mismatches in gradients | ~35 |
| Softmax + cross-entropy | Subtract max for stability | ~10 |
| Self-attention | Scaling by √d_k, masking | ~20 |

### Tier 2 — Should be comfortable (< 20 min)
| Algorithm | Key Trap | Lines |
|---|---|---|
| PCA | Must center data first | ~15 |
| Naive Bayes | Zero-frequency → Laplace smoothing | ~20 |
| Ridge regression | Lambda selection, feature scaling interaction | ~15 |
| Random Forest | Feature subsampling ratio, OOB estimation | ~30 |
| Batch normalization | Running stats at inference, gradient complexity | ~25 |
| NMS | IoU threshold sensitivity | ~20 |
| IoU | Coordinate system handling | ~8 |
| Beam search | Length normalization, EOS handling | ~25 |

### Tier 3 — Understand well enough to code slowly
| Algorithm | When They'd Ask |
|---|---|
| Q-learning (tabular) | If RL comes up and they want code |
| Matrix factorization (SGD) | RecSys depth probe |
| Dropout layer | DL architecture probe |
| Positional encoding | Transformer depth probe |
| Conv2D operation | CV depth probe |

---

## Cheat Sheet Template

Build this incrementally every day:

```
## CONCEPT: [Name]
- One-line explanation:
- Math (key equation):
- Why it works (intuition):
- When it fails / limitations:
- Common trap question + my answer:
- Connection to my experience:
- "Why?" chain (3 levels deep):
```

## Behavioral Story Bank

| # | Theme | Project Source | Situation | Action | Result | Google Value |
|---|---|---|---|---|---|---|
| 1 | Leadership | BMW CAIP | | | | |
| 2 | Failure + Learning | Thesis | | | | |
| 3 | Technical Disagreement | BMW / IEEE | | | | |
| 4 | Ambiguity | | | | | |
| 5 | Collaboration | IEEE Paper | | | | |
| 6 | Impact / Ownership | nebumind / BMW | | | | |

---

## Key Interview Behaviors (from all sources)

1. **Clarify before coding**: ask about constraints, edge cases, input format
2. **Think aloud**: narrate your reasoning, the interviewer evaluates your process
3. **Start with approach, not code**: "I'm thinking of using X because Y" before writing
4. **Test your code**: walk through with an example input, identify edge cases
5. **Discuss complexity**: time and space, unprompted
6. **Handle "why" chains**: each answer should naturally lead to the next level of depth
7. **Own what you don't know**: "I'm not sure about the exact formulation, but my intuition is..." is better than guessing confidently
