# Day 1 — Solutions: ML Fundamentals

---

## Q1 — Derive the Gradient

### Part 1: Gradient in matrix form

Write the loss in matrix form first. Let X be the (n × d) design matrix, y the (n × 1) target vector, w the (d × 1) weight vector. The predictions are Xw, and the residuals are (y - Xw).

```
L(w) = (1/n) ‖y - Xw‖²
     = (1/n) (y - Xw)ᵀ(y - Xw)
     = (1/n) (yᵀy - 2wᵀXᵀy + wᵀXᵀXw)
```

To get the gradient, differentiate each term with respect to w:

- ∂(yᵀy)/∂w = 0 (no dependence on w)
- ∂(2wᵀXᵀy)/∂w = 2Xᵀy
- ∂(wᵀXᵀXw)/∂w = 2XᵀXw (using the identity ∂(wᵀAw)/∂w = 2Aw for symmetric A)

```
∇wL = (1/n) (-2Xᵀy + 2XᵀXw)
    = (2/n) (XᵀXw - Xᵀy)
```

Or equivalently:

```
∇wL = -(2/n) Xᵀ(y - Xw)
```

The gradient is proportional to Xᵀ times the residual vector. Each feature's gradient component measures how correlated that feature is with the current residuals — the gradient points in the direction that reduces the residuals most.

### Part 2: Normal equation

Setting ∇wL = 0:

```
(2/n)(XᵀXw - Xᵀy) = 0
XᵀXw = Xᵀy
w* = (XᵀX)⁻¹Xᵀy
```

### Part 3: When does this fail?

The solution requires inverting XᵀX, which is a (d × d) matrix. It is invertible if and only if it has full rank, which requires rank(X) = d, meaning the columns of X are linearly independent.

This fails when:
- **d > n** (more features than samples): XᵀX has rank at most n < d, so it is singular. There are infinitely many solutions — the system is underdetermined.
- **Collinear features**: if two features are perfectly correlated (one is a linear combination of others), XᵀX is singular even when d ≤ n.

Ridge regression fixes this by adding λI:

```
w* = (XᵀX + λI)⁻¹Xᵀy
```

The eigenvalues of XᵀX + λI are the eigenvalues of XᵀX plus λ. Since λ > 0, all eigenvalues are strictly positive, so the matrix is always invertible regardless of the rank of X. The larger λ is, the more the solution is biased toward zero, but the more numerically stable it becomes.

---

## Q2 — From Likelihood to Loss (Student's t Noise)

### Part 1: Log-likelihood

For data point i, yᵢ = wᵀxᵢ + εᵢ, where εᵢ follows a t-distribution. The residual rᵢ = yᵢ - wᵀxᵢ plays the role of εᵢ.

```
log L(w) = Σᵢ log p(rᵢ)
         = Σᵢ [ const - ((ν+1)/2) · log(1 + rᵢ²/ν) ]
```

### Part 2: Loss function

Dropping constants and negating (to turn maximization into minimization):

```
L(w) = Σᵢ ((ν+1)/2) · log(1 + (yᵢ - wᵀxᵢ)² / ν)
```

This is proportional to:

```
L(w) = Σᵢ log(1 + rᵢ²/ν)
```

### Part 3: Comparison to MSE for large residuals

MSE penalizes residuals quadratically: a residual of 10 contributes 100 to the loss. The t-distribution loss penalizes logarithmically: for large rᵢ, log(1 + rᵢ²/ν) ≈ 2·log|rᵢ|. So a residual of 10 contributes roughly 2·log(10) ≈ 4.6 instead of 100.

This means outliers have far less influence on the optimal parameters. MSE aggressively adjusts the fit to reduce large residuals (because the penalty is quadratic), which lets a single outlier distort the entire model. The t-distribution loss treats large residuals as "expected" (the t-distribution has heavy tails), so it largely ignores them.

This is why t-distribution-based regression is called **robust regression** — it is robust to outliers.

### Part 4: As ν → ∞

As ν → ∞, the t-distribution converges to the Gaussian distribution (the heavy tails become lighter, approaching the Gaussian's exponential decay). In the loss:

```
lim(ν→∞) ν · log(1 + r²/ν) = r²
```

(by the limit log(1+x/ν)·ν → x as ν → ∞). So the loss converges to MSE. The t-distribution generalizes the Gaussian — ν controls how heavy the tails are, and MSE is the special case where the tails are Gaussian (ν = ∞).

---

## Q3 — Regularization Paths

### Part 1: Ridge (L2) as λ increases

At λ = 0, you get the unregularized OLS solution — weights are whatever fits the data best.

As λ increases, all weights shrink toward zero **smoothly and continuously**. No weight ever reaches exactly zero (for finite λ). The shrinkage is proportional to the weight's magnitude: large weights shrink faster. In the eigenspace of XᵀX, the shrinkage of each component is λᵢ/(λᵢ + λ) where λᵢ is the eigenvalue — directions with small eigenvalues (less supported by data) are shrunk the most.

As λ → ∞, all weights approach zero but never arrive.

### Part 2: Lasso (L1) as λ increases

At λ = 0, same as OLS. As λ increases, weights shrink, but now they hit **exactly zero** at finite values of λ. The least important features (those whose weights are smallest in the OLS solution, or those least correlated with the residuals) reach zero first.

The order in which weights reach zero **is meaningful** — it ranks features by importance. The entire path of solutions as λ varies is called the **regularization path**, and the sequence of features entering/exiting the model is the basis of the **LARS** (Least Angle Regression) algorithm.

At some critical λ, all weights are zero and the model predicts a constant.

### Part 3: Validation error vs λ

The curve is **U-shaped** (or more precisely, L-shaped that eventually flattens):

- **Small λ** (left): low bias, high variance. The model overfits. Validation error is high because the model memorized training noise.
- **Optimal λ** (middle): the sweet spot. Enough regularization to prevent overfitting, not so much that the model is too simple.
- **Large λ** (right): high bias, low variance. The model underfits — weights are near zero, the model is too simple to capture the true relationship. Validation error is high because the model cannot represent the signal.

The U-shape is the bias-variance tradeoff made visible. Increasing λ decreases variance (less sensitivity to training data) but increases bias (systematic underprediction of complexity). The minimum of the U is where total error = bias² + variance is minimized.

---

## Q4 — Elastic Net

### Part 1: Corresponding prior

The MAP objective is log-likelihood + log-prior. The L1 term corresponds to a Laplace prior and the L2 term corresponds to a Gaussian prior. Adding both log-priors means multiplying the densities (log of a product = sum of logs):

```
p(w) ∝ exp(-λ₁|w|) · exp(-λ₂w²/2)
```

This is a **product of Laplace and Gaussian densities** — a distribution that has a sharp peak at zero (from the Laplace) and light tails (from the Gaussian). It concentrates probability at zero more than either distribution alone, while also penalizing very large weights more aggressively than Laplace alone.

### Part 2: Why Elastic Net helps with correlated features

When two features x₁ and x₂ are highly correlated, they contain nearly the same information. Lasso faces an arbitrary choice: it picks one and zeros out the other. Which one it picks is sensitive to noise in the data — a tiny change in the training set can swap which feature is selected. This instability is problematic both for prediction (high variance) and interpretation (unreliable feature selection).

The L2 term encourages the weights to be spread out rather than concentrated on one feature. For two perfectly correlated features, L2's optimum is to split the weight equally (w₁ = w₂ = w/2), because w₁² + w₂² is minimized when the weights are equal (by the AM-QM inequality). So the L2 term acts as a stabilizer: it tells lasso "if two features are equally good, use both, don't pick arbitrarily."

Mathematically: with pure L1, the solution can slide along the line w₁ + w₂ = c (any split is equally penalized). The L2 term breaks this degeneracy by preferring the equal split.

### Part 3: When to use Elastic Net

Elastic Net is the right choice when:
- You have **many correlated features** (e.g., gene expression data where genes in the same pathway are correlated, or NLP features from similar n-grams)
- You want **feature selection** (so pure L2 is out — it never zeros anything)
- But you want **grouped selection** — if two correlated features are both relevant, you want both included, not an arbitrary one

A concrete example: predicting disease risk from thousands of gene expression measurements. Many genes are co-regulated and correlated. Lasso would pick one gene from each correlated group, making biological interpretation misleading. Elastic Net selects the entire group.

---

## Q5 — The Interview Question

**Setup:** 500 features, 1000 training examples. The feature-to-sample ratio is 1:2, which is in the danger zone for overfitting — not catastrophically underdetermined (that would be d > n), but close enough that an unregularized model will almost certainly overfit.

**Recommendation:** Start with **Lasso (L1) or Elastic Net**.

With 500 features, it is very likely that many are irrelevant or redundant. Lasso performs feature selection automatically, reducing the effective model complexity. If you suspect correlated features (neighborhood statistics often correlate with each other, e.g., median income, average education, property tax rate), Elastic Net is better — it selects groups of correlated features rather than arbitrarily picking one.

Ridge is a reasonable alternative if you believe all 500 features contribute (unlikely with real estate data), but it won't tell you which features matter.

**Validation:** Use k-fold cross-validation (k = 5 or 10) to select the regularization strength λ. Monitor:
- The gap between training MSE and validation MSE — a large gap signals overfitting
- The number of non-zero weights in the lasso solution — if only 20 out of 500 features survive, that is a strong signal about feature relevance
- Residual plots — check for non-linearity or heteroscedasticity (non-constant variance)

**If it underperforms:** Try gradient boosted trees (XGBoost/LightGBM) — they handle feature interactions and non-linearity automatically, work well with many features, and have built-in regularization. If interpretability matters, use the lasso solution to select features first, then fit a simpler model on the selected subset.
