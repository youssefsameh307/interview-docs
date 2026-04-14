# Google Round 1 — 2-Week Preparation Plan

## Your Two Interviews
1. **AI/ML Domain Specific** (45 min) — fundamentals + drill-down + possible live coding
2. **Googlyness & Leadership** (45 min) — behavioral STAR stories

## Time Budget
- **~6–7 hours/day** (you're not working full-time)
- **Split: 75% ML Domain / 25% Behavioral** in Week 1, flipping to **60/40** in Week 2
- Every day ends with a 20-min review of personal notes / cheat sheet additions

---

## WEEK 1 — Build the Foundation

### Day 1: Supervised Learning Deep Dive
**ML Domain (5h)**
- **Linear Regression from first principles** (1.5h)
  - Derive the normal equation from the MSE loss
  - Why does OLS have a closed-form solution but logistic regression doesn't?
  - Implement linear regression from scratch in Python: gradient descent loop, no sklearn
  - Understand what happens when features are collinear (condition number of X^T X)
- **Logistic Regression** (1.5h)
  - Derive the cross-entropy loss from maximum likelihood estimation
  - Why sigmoid? What's the link function interpretation from GLMs?
  - Implement logistic regression from scratch: sigmoid, binary cross-entropy, gradient update
  - Decision boundary geometry — why is it linear in feature space?
- **Regularization** (2h)
  - L1 vs L2: the geometric intuition (diamond vs circle constraint regions)
  - Why does L1 produce sparsity? Walk through the subdifferential argument
  - Elastic net — when and why
  - Implement ridge regression from scratch, show how the penalty modifies the gradient
  - **Trap awareness**: regularization strength interacts with feature scaling. If you don't normalize, regularization penalizes large-scale features unfairly

**Behavioral (1h)**
- List 6–8 significant professional experiences from BMW, nebumind, thesis, and Bundeswehr
- For each, write a one-sentence summary of: situation, your role, the conflict/challenge, outcome

---

### Day 2: Classification, Evaluation & the Leakage Trap
**ML Domain (5h)**
- **SVMs** (1.5h)
  - Maximum margin intuition, support vectors, why only boundary points matter
  - The kernel trick: what it actually does (implicit high-dimensional mapping)
  - RBF kernel — what does gamma control? What happens as gamma → ∞?
  - When SVMs beat neural nets (small data, high-dimensional, clear margin)
- **Evaluation Metrics** (1.5h)
  - Precision, recall, F1, ROC-AUC, PR-AUC — when to use which
  - Why accuracy is misleading for imbalanced data
  - Calibration: what it means for a model to output well-calibrated probabilities
  - Implement: confusion matrix, precision, recall, F1 from scratch given y_true and y_pred
- **Data Leakage & Pipeline Integrity** (2h)
  - The "missing values" trap: always split before computing statistics
  - Feature engineering leakage: target encoding, time-series lookahead
  - Cross-validation leakage: preprocessing must happen inside the fold
  - Implement: a correct train/val/test pipeline with imputation fitted only on train
  - **Drill yourself**: "I have a dataset with 15% missing values. Walk me through what you do." Practice the answer until it's automatic

**Behavioral (1h)**
- Draft STAR stories for 3 themes: **leadership under ambiguity**, **technical disagreement**, **failure and learning**
- Use your BMW CAIP experience for at least one (e.g., multi-agent orchestration architectural decisions)

---

### Day 3: Tree-Based Methods & Ensemble Theory
**ML Domain (5h)**
- **Decision Trees** (1.5h)
  - Information gain, Gini impurity, entropy — derive each, know when to prefer which
  - How does a tree decide the split point for continuous features? (sorted scan, O(n log n))
  - Pruning: pre-pruning (max depth, min samples) vs post-pruning (cost-complexity)
  - Implement: a simple decision tree classifier from scratch (even just for 2 features) — the point is understanding the recursive split logic
- **Random Forests & Bagging** (1h)
  - Why bagging reduces variance but not bias (think about the variance of the mean of correlated estimators)
  - Feature subsampling: sqrt(p) for classification, p/3 for regression — why?
  - Out-of-bag estimation as free cross-validation
- **Boosting** (1.5h)
  - AdaBoost: sequential reweighting of misclassified samples
  - Gradient Boosting: fitting residuals, learning rate as shrinkage
  - XGBoost/LightGBM: what makes them fast (histogram binning, leaf-wise growth)
  - Bias-variance lens: boosting reduces bias, bagging reduces variance
- **Bias-Variance Tradeoff** (1h)
  - Derive the decomposition: E[(y - f̂(x))²] = Bias² + Variance + Irreducible noise
  - Connect to model complexity: underfitting (high bias) vs overfitting (high variance)
  - How does each algorithm you've studied sit on this spectrum?
  - **Trap awareness**: "How would you reduce variance?" — if you only say "more data" you've missed regularization, ensemble methods, feature selection, early stopping

**Behavioral (1h)**
- Draft STAR stories for: **collaboration across teams**, **taking ownership of something broken**, **impact you drove without authority**
- Thesis defense + IEEE paper coordination are good sources here

---

### Day 4: Unsupervised Learning & Clustering
**ML Domain (5h)**
- **K-Means** (1.5h)
  - The algorithm: assignment + update steps, convergence guarantee (monotonic decrease of objective)
  - K-Means as coordinate descent on the within-cluster sum of squares
  - Initialization matters: K-Means++ and why random init can fail catastrophically
  - Choosing K: elbow method, silhouette score, gap statistic
  - Implement K-Means from scratch including K-Means++ initialization
- **Other Clustering** (1.5h)
  - DBSCAN: density-based, doesn't need K, handles arbitrary shapes. Core points, border points, noise
  - Hierarchical clustering: agglomerative vs divisive, linkage criteria (single, complete, Ward's)
  - Gaussian Mixture Models: soft clustering, EM algorithm, relationship to K-Means (GMM with fixed spherical covariance → K-Means)
- **Dimensionality Reduction** (2h)
  - PCA: eigendecomposition of covariance matrix, maximizing variance interpretation
  - When PCA fails: non-linear manifolds (Swiss roll), motivating t-SNE/UMAP
  - t-SNE: why it's for visualization only, perplexity parameter, crowding problem
  - Implement PCA from scratch: center data, compute covariance, eigendecompose, project
  - **Trap awareness**: "When would you use PCA before training?" — not always; tree-based methods don't benefit, and you lose interpretability. The answer reveals whether you think critically or apply techniques by rote

**Behavioral (1h)**
- Refine your top 3 stories — practice telling each in under 2 minutes
- Time yourself; the STAR response should be 1.5–2 min, leaving room for follow-ups

---

### Day 5: Deep Learning Fundamentals
**ML Domain (5h)**
- **Neural Network Mechanics** (2h)
  - Forward pass: weighted sum → activation → next layer. Implement a 2-layer MLP forward pass from scratch
  - Activation functions: ReLU (and dying ReLU problem), sigmoid (vanishing gradient), tanh, GELU
  - Why ReLU works: non-saturating gradient, sparse activation, computational cheapness
  - Softmax: derive it from the multinomial logistic regression perspective
- **Backpropagation** (2h)
  - Derive backprop for a 2-layer network with MSE loss, step by step
  - The chain rule applied to computational graphs — this connects directly to your thesis work (differentiable rendering is just backprop through a rendering pipeline)
  - Implement backprop from scratch for a simple 2-layer MLP
  - Vanishing/exploding gradients: causes, solutions (residual connections, careful init, gradient clipping, batch norm)
- **Optimizers** (1h)
  - SGD → Momentum → RMSProp → Adam: the evolution and why each step was needed
  - Learning rate schedules: step decay, cosine annealing, warmup
  - Batch size effects: large batches → sharper minima, small batches → implicit regularization
  - **Drill**: "Explain Adam to me" — you should be able to say: it's momentum on the gradient (first moment) + RMSProp scaling (second moment) + bias correction, in one breath

**Behavioral (1h)**
- Draft 2 more stories: **navigating ambiguity** and **a time you had to learn something quickly**
- Your thesis pivot or BMW onboarding into Ray/Kubernetes could work here

---

### Day 6: CNNs, RNNs & Architecture Intuition
**ML Domain (5h)**
- **CNNs** (2h)
  - Convolution operation: what it computes, parameter sharing, translation equivariance
  - Receptive field: how it grows with depth, why this matters for capturing spatial hierarchy
  - Pooling: max vs average, stride as alternative to pooling
  - Classic architectures: LeNet → AlexNet → VGG → ResNet progression and what each solved
  - ResNet skip connections: why they help gradient flow (identity mapping in the backward pass)
  - Your edge: you worked with visual computing at TUM. Connect CNNs to your renderer's image-space reasoning
- **RNNs, LSTMs, Transformers** (2h)
  - Vanilla RNN: unrolled computation, why gradients vanish/explode over long sequences
  - LSTM: the gate mechanism (forget, input, output), how it solves vanishing gradients
  - Transformers: self-attention as soft dictionary lookup, positional encoding, why attention is O(n²)
  - Why transformers replaced RNNs: parallelization, long-range dependencies, scaling behavior
- **Practical Architecture Decisions** (1h)
  - When to use CNNs vs fully connected (spatial structure in data)
  - When RNNs still make sense (online/streaming, very long sequences with linear attention)
  - Transfer learning: why it works (lower layers learn general features), when to freeze vs fine-tune
  - **Drill**: "You have an image classification task with 1000 labeled images. What do you do?" — the answer involves transfer learning, data augmentation, regularization, NOT training from scratch

**Behavioral (1h)**
- Review all stories so far. Pick your top 5 — these should cover: leadership, conflict, failure, ambiguity, collaboration
- Do one full mock behavioral answer out loud, recording yourself. Listen back for filler words and vague language

---

### Day 7: ML Coding Sprint + Week 1 Review
**ML Coding Practice (4h)**
- Implement from scratch, timed (25 min each):
  1. Logistic regression with mini-batch SGD
  2. K-Means with K-Means++ init
  3. A simple decision tree (binary splits, information gain)
  4. 2-layer neural network with backprop (forward + backward)
  5. PCA (center, covariance, eigen, project)
  6. KNN classifier
  7. Naive Bayes classifier
  8. Linear regression with L2 regularization
- For each: after implementing, write down the 1–2 "trap" questions an interviewer could ask about your implementation

**Week 1 Review (2h)**
- Review your cheat sheet / notes from the entire week
- Identify your 3 weakest areas — these become priorities for Week 2
- List every "why" question you couldn't answer fluently — research and fill gaps

**Behavioral Polish (1h)**
- Finalize your story bank: 5–6 stories, each tested out loud

---

## WEEK 2 — Deepen, Drill, and Simulate

### Day 8: Feature Engineering & Model Selection
**ML Domain (4h)**
- **Feature Engineering** (2h)
  - Categorical encoding: one-hot, label, target encoding (and why target encoding leaks without proper CV)
  - Feature scaling: when it matters (distance-based methods, gradient descent) vs when it doesn't (trees)
  - Feature interactions and polynomial features
  - Feature selection: filter (correlation, mutual information), wrapper (recursive elimination), embedded (L1, tree importance)
  - Handling imbalanced data: SMOTE, class weights, threshold tuning, stratified splitting
- **Model Selection & Hyperparameter Tuning** (2h)
  - Cross-validation: k-fold, stratified k-fold, time-series CV (no shuffle!)
  - Grid search vs random search vs Bayesian optimization — when to use which
  - The problem with tuning on test set (you need train/val/test, not train/test)
  - Learning curves: diagnosing underfitting vs overfitting from train/val loss curves
  - **Trap awareness**: "Your model's training accuracy is 99% but validation is 72%. What do you do?" This is a drill-down chain: overfitting → regularize/reduce capacity/more data → but also check for data leakage first

**Behavioral (2h)**
- Research Google's philosophy and values (their "Ten things we know to be true")
- Map each of your 5 stories to a specific Google value
- Practice one story with a friend or record + review

---

### Day 9: ML in Production & Debugging Models
**ML Domain (5h)**
- **Deployment & Monitoring** (2h)
  - Model serving: batch vs real-time inference, latency vs throughput tradeoffs
  - Model versioning and rollback strategies
  - Monitoring: data drift (covariate shift, concept drift), model performance decay
  - A/B testing for ML models: what metrics to track, how long to run
  - Connect to your BMW experience: you deployed RAG pipelines on Kubernetes — frame this as production ML
- **Debugging Poorly Performing Models** (2h)
  - Systematic approach: data first → features → model → hyperparameters → architecture
  - Error analysis: look at what the model gets wrong, find patterns
  - Ablation studies: remove components to understand contribution
  - Sanity checks: can the model overfit a tiny subset? If not, there's a bug
  - **Drill**: "Your model's accuracy dropped 5% after retraining on new data. Walk me through your debugging process." Practice this end-to-end
- **Loss Functions & Their Implications** (1h)
  - MSE vs MAE vs Huber: sensitivity to outliers, gradient behavior
  - Cross-entropy vs hinge loss: probabilistic vs geometric motivation
  - Custom loss functions: when you might need them (e.g., asymmetric costs)
  - Focal loss for imbalanced detection — connects to your CV background

**Behavioral (1.5h)**
- Practice the "failure" story until it's crisp
- Draft answers for: "Tell me about a time you disagreed with a technical decision and what happened"
- Your IEEE paper collaboration or RAG architecture decisions at BMW are gold here

---

### Day 10: Project Narratives & Depth Drilling
**ML Domain (5h)**
- **Prepare your project stories for ML depth** (3h)
  - **BMW CAIP**: RAG/GraphRAG pipeline
    - What retrieval strategy did you use? Why not alternatives?
    - How did you evaluate retrieval quality? (MRR, recall@k, etc.)
    - What were the failure modes? How did you debug hallucination vs retrieval failure?
    - Multi-agent orchestration: why Ray? What were the alternatives? How did you handle agent failures?
    - The IEEE paper: what was the core finding? What would you do differently?
  - **Thesis**: Variance reduction for inverse path tracing
    - Frame this as an ML problem: you're optimizing a differentiable renderer using gradient-based methods
    - The VSLF + SH cache: this is a learned function approximation for radiance — connect to neural network function approximation
    - Variance reduction: connect to why batch size and gradient estimation matter in SGD
    - What was the 1.48 dB improvement in practical terms?
  - **nebumind**: Time-series anomaly detection
    - What algorithm did you use? Why?
    - How did you handle the absence of labeled anomalies? (likely unsupervised or semi-supervised)
    - What was the production impact?
  - For each project: prepare for 3 levels of "why" follow-ups
- **Rapid-fire concept review** (2h)
  - Go through your cheat sheet
  - For each concept, ask yourself: "Why does this work?" and "When does this fail?"
  - Fill any remaining gaps

**Behavioral (1.5h)**
- Mock behavioral interview: have someone ask you 3 random behavioral questions, respond in STAR format
- If no partner available, use a random question generator and record yourself

---

### Day 11: Trap Questions & Edge Cases
**ML Domain (5h)**
- **Curated trap question practice** (3h) — for each, formulate your answer, then stress-test it:
  1. "You have a dataset with 1M samples and 10K features. How do you approach this?" (curse of dimensionality, but also: do you even need all features?)
  2. "Your model performs great on validation but poorly in production. Why?" (data drift, train/serve skew, feature pipeline bugs, different populations)
  3. "Should you always use deep learning?" (no — tabular data, small datasets, interpretability requirements)
  4. "How do you handle a dataset where 99% of labels are class A?" (don't just say SMOTE — discuss evaluation metrics, business cost of FP vs FN, threshold tuning, stratified sampling)
  5. "Explain the bias-variance tradeoff using a concrete example from your work" (connect to your thesis: variance in Monte Carlo gradient estimates)
  6. "You're building a classifier and your ROC-AUC is 0.95 but stakeholders are unhappy. What's wrong?" (calibration, threshold choice, class imbalance making AUC misleading, wrong metric for the business problem)
  7. "What's the difference between bagging and boosting?" (don't just describe — explain the variance vs bias reduction mechanism)
  8. "When would you use a simple model over a complex one?" (interpretability, small data, latency constraints, regulatory requirements, Occam's razor)
- **ML coding under interview conditions** (2h)
  - Pick 3 algorithms you haven't coded this week
  - Implement each in 20 minutes on a blank file, no references
  - After each: review for bugs, edge cases, and potential interviewer questions

**Behavioral (1.5h)**
- Practice answering questions you haven't prepared for (simulate the unexpected)
- Themes to cover: "Tell me about a time you received critical feedback", "Describe when you had to make a decision with incomplete information"

---

### Day 12: Mock ML Domain Interview
**Full Mock Interview Simulation (2.5h)**
- **Setup**: 45-minute timer, no notes, no browser, blank code editor
- **Simulate the format**: start with a concept question, drill down 3 levels, then a live coding task
- Example mock flow:
  1. "Explain gradient descent" → "What can go wrong?" → "How does Adam address those issues?" → "When would you NOT use Adam?" → "Derive the update rule"
  2. "Implement logistic regression from scratch. Now add L2 regularization. Now handle multi-class."
- **Post-mock review (1h)**: where did you hesitate? Where did your explanation get fuzzy? Where did your code have bugs?

**Second Mock or Peer Session (2h)**
- If you have a peer (Kaveh, Karim, or another TUM friend), do a live mock
- If not, use the rubber duck method: explain each concept to an imaginary interviewer out loud. The moment you stumble, that's your gap

**Behavioral Mock (1.5h)**
- Full 45-minute behavioral mock: 4–5 questions, STAR format, timed
- Focus on conciseness — your stories should be 90 seconds, not 4 minutes

---

### Day 13: Weak Spots & Google-Specific Prep
**ML Domain — Target Your Gaps (4h)**
- By now you know your weak areas from the mocks. Spend today exclusively on those
- Common gap areas for your profile (predict based on your background):
  - Classical ML theory (SVMs, kernel methods, ensemble math) — your work is more applied/systems
  - Probability and statistics foundations (Bayes' theorem applications, MLE vs MAP, conjugate priors)
  - Time-series methods beyond anomaly detection (ARIMA, exponential smoothing, stationarity)
- If these aren't your actual gaps, substitute with whatever the mocks revealed

**Google-Specific Context (1.5h)**
- Read 3–4 recent Google AI Blog posts (particularly on areas relevant to the role you applied for)
- Understand Google's ML stack at a high level: TensorFlow, JAX, TPUs, Vertex AI
- Think about: if they ask "how would you approach X at Google scale," what does "Google scale" mean? (billions of data points, distributed training, serving at millisecond latency)
- Your JAX exploration is an asset here — be ready to discuss JAX vs PyTorch tradeoffs

**Behavioral (1.5h)**
- Final polish on all stories
- Prepare a 60-second "tell me about yourself" that highlights: TUM Visual Computing → nebumind production ML → BMW GenAI/RAG/agents → looking for a role where I can build ML systems at scale

---

### Day 14: Final Review & Rest
**Morning: Cheat Sheet Review (2h)**
- Read through all your notes end-to-end
- For each concept, do one "explain it in 30 seconds" pass
- Review your ML code implementations — make sure you could reproduce the top 5 from memory

**Midday: One Final Light Mock (1.5h)**
- Quick 20-minute concept drill (random topics, explain out loud)
- Quick 20-minute code implementation (one algorithm from scratch)
- Quick 15-minute behavioral (one story, full STAR)
- This is a confidence check, not a cramming session

**Afternoon: Rest and Logistics**
- Stop studying by 3–4 PM
- Confirm interview logistics (time zone, link, equipment)
- Light exercise, good meal, early sleep

---

## Cheat Sheet Template

Build this progressively throughout the 2 weeks:

```
## CONCEPT: [Name]
- One-sentence explanation:
- Why it works (math intuition):
- When it fails / limitations:
- Common trap question:
- My answer to "why":
- Connection to my experience:
```

## ML Coding Checklist — Algorithms to Implement from Scratch

| Algorithm | Core Math | Lines | Key Trap |
|---|---|---|---|
| Linear Regression (GD) | MSE gradient | ~15 | Feature scaling impact |
| Logistic Regression | Sigmoid + BCE | ~20 | Numerical stability (log(0)) |
| K-Means | Assignment + centroid update | ~25 | Initialization sensitivity |
| KNN | Distance computation | ~15 | Curse of dimensionality |
| Naive Bayes | Bayes theorem + independence | ~20 | Zero frequency problem (Laplace smoothing) |
| Decision Tree | Information gain / Gini | ~40 | Overfitting without pruning |
| PCA | Covariance + eigen | ~15 | Centering before decomposition |
| 2-Layer MLP + Backprop | Chain rule | ~35 | Gradient shape mismatches |
| Ridge Regression | MSE + L2 penalty gradient | ~15 | Lambda selection |
| Perceptron | Linear threshold | ~10 | Only linearly separable data |

## Behavioral Story Bank Template

| Theme | Project | Situation (1 sentence) | Action (2 sentences) | Result (1 sentence) | Google Value |
|---|---|---|---|---|---|
| Leadership | BMW CAIP | ... | ... | ... | ... |
| Failure | Thesis | ... | ... | ... | ... |
| Conflict | ... | ... | ... | ... | ... |
| Ambiguity | ... | ... | ... | ... | ... |
| Collaboration | IEEE Paper | ... | ... | ... | ... |

---

## Daily Rhythm

| Block | Time | Activity |
|---|---|---|
| Morning | 9:00–12:00 | ML theory deep dive (concepts + math) |
| Lunch | 12:00–13:00 | Break |
| Afternoon | 13:00–15:30 | ML coding implementation |
| Break | 15:30–16:00 | Walk / rest |
| Late Afternoon | 16:00–17:30 | Behavioral prep |
| Evening | 17:30–18:00 | Cheat sheet updates + review |