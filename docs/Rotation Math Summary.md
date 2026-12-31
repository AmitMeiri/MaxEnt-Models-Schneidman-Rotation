# Rotation Math Summary — Pairwise Maximum Entropy Models for Neural Populations

> **Language / שפה:** This document is written first in **English** ([Part I](#part-i-english)) and then in full in **Hebrew** ([חלק ב': עברית](#חלק-ב-עברית)).
>
> **Conventions used throughout (matching `pairwise_model.py`):**
> - Binary population state: $x = (x_1, \dots, x_N) \in \{0, 1\}^N$ ($x_i = 1$: neuron $i$ spikes; $x_i = 0$: silent).
> - Positive-exponent Boltzmann convention: $P(x) = \frac{1}{Z}\exp(E(x))$.
> - Number of neurons: $N$; number of observed data samples: $M$; number of features/parameters: $K = N + \binom{N}{2}$.

---

# Part I: English

## 1. Maximum Entropy Models and the Boltzmann Distribution

### The Problem
For $N$ binary neurons, a full population state $x \in \{0, 1\}^N$ can take $2^N$ possible configurations. Estimating $P(x)$ directly by counting pattern frequencies requires vastly more than $2^N$ samples—impossible even for $N = 30$ ($2^{30} \approx 10^9$).

Instead, we measure a compact set of reliable empirical statistics—the feature expectations $\langle f_k(x) \rangle_{\text{data}}$ (specifically firing rates $\langle x_i \rangle$ and pairwise co-firing $\langle x_i x_j \rangle$)—and ask: **among all probability distributions consistent with these measurements, which one makes the fewest additional assumptions?**

### Deriving the Boltzmann Formula via Lagrange Multipliers
The Principle of Maximum Entropy (Jaynes, 1957; Schneidman et al., 2006) selects $P(x)$ to maximize the Shannon entropy:
$$S[P] = -\sum_{x \in \{0,1\}^N} P(x) \ln P(x)$$
subject to:
1. Normalization: $\sum_x P(x) = 1$,
2. Feature constraints: $\sum_x P(x)\, f_k(x) = \langle f_k \rangle_{\text{data}}$ for $k = 1, \dots, K$.

We form the Lagrangian with multipliers $\lambda_0$ and $\boldsymbol{\theta} = (\theta_1, \dots, \theta_K)$:
$$\mathcal{J}[P] = -\sum_x P(x)\ln P(x) + \lambda_0\!\left(\sum_x P(x) - 1\right) + \sum_{k=1}^K \theta_k \!\left(\sum_x P(x) f_k(x) - \langle f_k \rangle_{\text{data}}\right)$$

Differentiating with respect to a single state probability $P(x)$ and setting to zero:
$$\frac{\partial \mathcal{J}}{\partial P(x)} = -\ln P(x) - 1 + \lambda_0 + \sum_{k=1}^K \theta_k f_k(x) = 0$$

Solving for $P(x)$:
$$P(x) = \exp(\lambda_0 - 1) \exp\!\left(\sum_{k=1}^K \theta_k f_k(x)\right) = \frac{1}{Z} \exp\!\big(E(x)\big)$$

### Structure, Energy, and Partition Function
For the **pairwise model**, the features are $f(x) = \big(x_1, \dots, x_N,\; x_1 x_2, \dots, x_{N-1}x_N\big)$ and the Lagrange multipliers are $\boldsymbol{\theta} = (\mathbf{h}, \mathbf{J})$:

- **Energy (score / log-unnormalized weight):**
  $$E(x) = \sum_{i=1}^N h_i x_i + \sum_{i < j} J_{ij} x_i x_j = x^\top B x$$
  where $B$ is upper-triangular with $h_i$ on the diagonal and $J_{ij}$ above it (since $x_i^2 = x_i$ for $x_i \in \{0,1\}$).
  - $h_i$ controls the intrinsic excitability of neuron $i$.
  - $J_{ij}$ controls the direct effective interaction between neurons $i$ and $j$ ($J_{ij} > 0$: co-firing favored; $J_{ij} < 0$: co-firing suppressed).
  - Under the **positive convention** $P(x) = e^{E(x)}/Z$, **higher $E(x)$ means higher probability**.

- **Partition Function (normalizing constant):**
  $$Z(\mathbf{h}, \mathbf{J}) = \sum_{x \in \{0,1\}^N} \exp\!\big(E(x)\big)$$
  Beyond guaranteeing $\sum_x P(x) = 1$, $\ln Z$ is a **cumulant-generating function**:
  $$\frac{\partial \ln Z}{\partial \theta_k} = \frac{1}{Z} \sum_x f_k(x) e^{E(x)} = \langle f_k \rangle_{\text{model}}, \qquad \frac{\partial^2 \ln Z}{\partial \theta_k \partial \theta_\ell} = \text{Cov}_{\text{model}}\big(f_k, f_\ell\big)$$

> **Mini-example ($N=2$):** With $h_1 = h_2 = -1$ and $J_{12} = 2$, the 4 states have energies $E(00) = 0$, $E(10) = -1$, $E(01) = -1$, $E(11) = -1 - 1 + 2 = 0$. Thus $Z = 1 + e^{-1} + e^{-1} + 1 \approx 2.736$, and $P(11) = P(00) \approx 0.365$ while $P(10) = P(01) \approx 0.135$. The positive coupling $J_{12} = 2$ makes the two neurons prefer to be synchronized (both off or both on).

---

## 2. Why Maximizing Log-Likelihood Preserves the Features and Marginals

### Bayesian / Bialek Perspective (as in `drafts.lyx`)
Suppose we observe $M$ i.i.d. population patterns $\{x^{(1)}, \dots, x^{(M)}\}$ and want the most probable parameters $(\mathbf{h}, \mathbf{J})$ given the data. By Bayes' rule:
$$P\!\left(\mathbf{h}, \mathbf{J} \mid \{x^{(m)}\}\right) = \frac{P(\mathbf{h}, \mathbf{J}) \, P\!\left(\{x^{(m)}\} \mid \mathbf{h}, \mathbf{J}\right)}{P\!\left(\{x^{(m)}\}\right)}$$

Substituting the Boltzmann likelihood for $M$ independent samples:
$$\begin{aligned}
P\!\left(\{x^{(m)}\} \mid \mathbf{h}, \mathbf{J}\right)
&= \prod_{m=1}^M \frac{1}{Z} \exp\!\left(\sum_i h_i x_i^{(m)} + \sum_{i<j} J_{ij} x_i^{(m)} x_j^{(m)}\right) \\
&= \frac{1}{Z^M} \exp\!\left(M \sum_i h_i \langle x_i \rangle_{\text{data}} + M \sum_{i<j} J_{ij} \langle x_i x_j \rangle_{\text{data}}\right)
\end{aligned}$$

Taking the natural logarithm and dividing by $M$:
$$\frac{1}{M}\ln P\!\left(\mathbf{h}, \mathbf{J} \mid \{x^{(m)}\}\right) = \underbrace{\frac{\ln P(\mathbf{h}, \mathbf{J}) - \ln P(\{x^{(m)}\})}{M}}_{\text{constant for flat prior (or } \to 0 \text{ as } M \to \infty\text{)}} + \underbrace{\sum_i h_i \langle x_i \rangle_{\text{data}} + \sum_{i<j} J_{ij} \langle x_i x_j \rangle_{\text{data}} - \ln Z(\mathbf{h}, \mathbf{J})}_{\mathcal{L}(\mathbf{h}, \mathbf{J}) \;=\; \frac{1}{M}\sum_{m=1}^M \ln P(x^{(m)} \mid \mathbf{h}, \mathbf{J})}$$

Two crucial facts immediately follow:
1. **Sufficient statistics:** The average log-likelihood $\mathcal{L}(\mathbf{h}, \mathbf{J})$ depends on the entire dataset *only* through the empirical marginals $\langle x_i \rangle_{\text{data}}$ and $\langle x_i x_j \rangle_{\text{data}}$.
2. **Stationary point = exact marginal matching:** Differentiating $\mathcal{L}$ with respect to any parameter $\theta_k$ (using $\frac{\partial \ln Z}{\partial \theta_k} = \langle f_k \rangle_{\text{model}}$):
   $$\frac{\partial \mathcal{L}}{\partial \theta_k} = \langle f_k \rangle_{\text{data}} - \langle f_k \rangle_{\text{model}} = 0 \iff \langle f_k \rangle_{\text{model}} = \langle f_k \rangle_{\text{data}}$$

Equivalently, minimizing the Negative Log-Likelihood $\text{NLL}(\boldsymbol{\theta}) = -\mathcal{L}(\boldsymbol{\theta})$ is identical to minimizing $D_{\text{KL}}(P_{\text{data}} \| P_{\text{model}})$ since $\text{NLL} = S[P_{\text{data}}] + D_{\text{KL}}(P_{\text{data}} \| P_{\text{model}})$. Furthermore, the Hessian of $\text{NLL}$ is:
$$\nabla^2_{\boldsymbol{\theta}} \text{NLL}(\boldsymbol{\theta}) = \nabla^2_{\boldsymbol{\theta}} \ln Z(\boldsymbol{\theta}) = \text{Cov}_{\text{model}}(f) \succeq 0$$
Because every covariance matrix is positive semi-definite, **$\text{NLL}$ is convex**—there are no spurious local minima, and gradient descent converges to the unique distribution that matches all empirical features.

> **Mini-example ($N=1$):** For one neuron with empirical firing rate $\langle x_1 \rangle_{\text{data}} = p$, $Z(h) = 1 + e^h$ and $\mathcal{L}(h) = h p - \ln(1 + e^h)$. Setting $\mathcal{L}'(h) = p - \frac{e^h}{1 + e^h} = 0$ gives $\langle x_1 \rangle_{\text{model}} = \frac{e^h}{1+e^h} = p \implies h^* = \ln\frac{p}{1-p}$.

---

## 3. Determining a Stopping Condition for SGD Training

### General Principle: Stopping at the Statistical Noise Floor
Suppose you fit any probabilistic model to match empirical feature averages $\bar{f}_k = \frac{1}{M}\sum_{m=1}^M f_k(x^{(m)})$ computed from $M$ i.i.d. samples. Because $M$ is finite, each $\bar{f}_k$ is a noisy estimate of the true expectation $\mu_k = \mathbb{E}[f_k(x)]$.

For **any** random variable $f_k(x)$ with variance $\text{Var}(f_k)$, the variance and standard error (std) of its sample mean over $M$ i.i.d. draws are:
$$\text{Var}(\bar{f}_k) = \frac{1}{M^2}\sum_{m=1}^M \text{Var}\!\big(f_k(x^{(m)})\big) = \frac{\text{Var}(f_k)}{M} \implies \sigma_k = \sqrt{\frac{\text{Var}(f_k)}{M}}$$
(In general, $\text{Var}(f_k)$ is estimated by the sample variance $s_k^2 = \frac{1}{M-1}\sum_{m=1}^M (f_k(x^{(m)}) - \bar{f}_k)^2$.)

**General stopping rule:** Once the model's predicted feature $\langle f_k \rangle_{\text{model}}$ falls within $\sim 1\,\sigma_k$ of $\bar{f}_k$, the remaining gap is indistinguishable from random sampling noise—we may already be *closer* to the true $\mu_k$ than $\bar{f}_k$ itself is! Pushing the error to $0$ wastes compute and **overfits sampling noise**. Therefore, we stop when every feature satisfies:
$$\left|\bar{f}_k - \langle f_k \rangle_{\text{model}}\right| \le \alpha \, \sigma_k \qquad (\text{for a chosen } \alpha \in (0, 1])$$

### Specializing to Our Binary Pairwise Model
For binary neurons $x_i \in \{0,1\}$, every feature $f_k(x)$ (whether $x_i$ or $x_i x_j$) takes values in $\{0, 1\}$—it is a **Bernoulli random variable** with true success probability $p_k$ and exact variance $\text{Var}(f_k) = p_k(1 - p_k)$. Plugging this into the general formula gives:
$$\sigma_k^{\text{data}} = \sqrt{\frac{p_k(1 - p_k)}{M}}$$

### Plugging In $m_k^{\text{emp}}$ Instead of the Unknown $p_k$ (When It Works vs. Fails)
Since the true $p_k$ is unknown, we substitute the empirical marginal $m_k^{\text{emp}} = \bar{f}_k$:
$$\hat{\sigma}_k^{\text{data}} = \sqrt{\frac{m_k^{\text{emp}}\big(1 - m_k^{\text{emp}}\big)}{M}}$$

- **Why this is valid (typical regime):** By the Law of Large Numbers, $m_k^{\text{emp}} = p_k + O(1/\sqrt{M})$. Moreover, $\sqrt{p(1-p)}$ is smooth and flat away from $0$ and $1$, so a small estimation error in $p_k$ barely changes $\hat{\sigma}_k^{\text{data}}$.
- **When it fails (rare events / small $M$, roughly $M p_k \lesssim 5$):**
  - If a neuron or pair never fires in the sample ($m_k^{\text{emp}} = 0$) or always fires ($m_k^{\text{emp}} = 1$), the plug-in formula gives **$\hat{\sigma}_k^{\text{data}} = 0$** (and more generally, severely *underestimates* the true $\sigma_k$ when only 1–2 events are observed).
  - **Influence on training:** With $\hat{\sigma}_k = 0$, the stopping condition $|m_k^{\text{emp}} - m_k^{\text{model}}| \le \alpha \hat{\sigma}_k$ becomes **impossible to satisfy** (since a Boltzmann probability is strictly positive, $m_k^{\text{model}} > 0$). SGD keeps running indefinitely, driving the corresponding parameter $h_i$ or $J_{ij} \to \pm\infty$ and overfitting the rare feature.
  - **Fix (used in `pairwise_model.py`):** Clamp $m_k^{\text{emp}}$ to $[\frac{1}{M}, 1 - \frac{1}{M}]$ (or apply Laplace smoothing $\frac{k+1}{M+2}$), guaranteeing a non-zero noise floor $\hat{\sigma}_k \gtrsim \frac{1}{M}$.

### Exact vs. MCMC Training Stopping Rules
1. **Exact training (`train_regularized`):** Only the data has finite-sample noise. Stop when $\forall k,\; |m_k^{\text{emp}} - m_k^{\text{model}}| \le \alpha \, \hat{\sigma}_k^{\text{data}}$.
   *(Global $\chi^2$ alternative: stop when $\sum_{k=1}^K \left(\frac{m_k^{\text{emp}} - m_k^{\text{model}}}{\hat{\sigma}_k}\right)^2 \le \alpha K$.)*

2. **MCMC training (`train_mcmc`):** Now $m_k^{\text{model}}$ is *also* a sample mean of $M_{\text{mcmc}}$ binary draws. Since the data and MCMC samples are independent, **their variances add**:
   $$\text{Var}\!\left(m_k^{\text{emp}} - m_k^{\text{model}}\right) = \text{Var}\!\left(m_k^{\text{emp}}\right) + \text{Var}\!\left(m_k^{\text{model}}\right) \approx m_k^{\text{emp}}(1 - m_k^{\text{emp}})\left(\frac{1}{M} + \frac{1}{M_{\text{mcmc}}}\right)$$
   giving the combined noise floor:
   $$\hat{\sigma}_k^{\text{total}} = \sqrt{m_k^{\text{emp}}\big(1 - m_k^{\text{emp}}\big)\left(\frac{1}{M} + \frac{1}{M_{\text{mcmc}}}\right)}$$
   We stop once $|m_k^{\text{emp}} - m_k^{\text{model}}| \le \alpha \, \hat{\sigma}_k^{\text{total}}$ for all $k$ (at full $M_{\text{mcmc}}$).

> **Mini-example:** With $M = 1{,}000$ data samples and $m_k^{\text{emp}} = 0.2$, $\hat{\sigma}_k^{\text{data}} = \sqrt{0.2 \cdot 0.8 / 1000} \approx 0.0126$. With $M_{\text{mcmc}} = 5{,}000$, $\hat{\sigma}_k^{\text{total}} = \sqrt{0.16 \cdot (1/1000 + 1/5000)} \approx 0.0139$. Conversely, if a pair never co-fired ($m_k^{\text{emp}} = 0$), clamping to $1/M = 0.001$ gives $\hat{\sigma}_k^{\text{data}} \approx 0.001$ instead of $0$, preventing $J_{ij} \to -\infty$.

---

## 4. Entropy, Mutual Information, and Multi-Information ($I_2$, $I_N$)

### Entropy
The **Shannon entropy** of a discrete distribution $P(x)$ measures its average uncertainty (in nats using $\ln$, or bits using $\log_2$):
$$S[P] = -\sum_x P(x) \ln P(x)$$
A deterministic variable has $S = 0$; a uniform variable over $2^N$ states has the maximum possible entropy $S = N \ln 2$.

### Mutual Information (Two Variables)
For two random variables $X$ and $Y$, the **mutual information** quantifies how much knowing one reduces uncertainty about the other—equivalently, how far their joint distribution $P(X, Y)$ is from being independent $P(X)P(Y)$:
$$I(X; Y) = S[P(X)] + S[P(Y)] - S[P(X, Y)] = D_{\text{KL}}\!\big(P(X, Y) \,\|\, P(X)P(Y)\big) \ge 0$$
with $I(X; Y) = 0$ if and only if $X$ and $Y$ are independent.

### Multi-Information (Generalization to $N$ Variables)
**Multi-information** (also called *total correlation*) generalizes mutual information from 2 variables to an entire population of $N$ neurons $x = (x_1, \dots, x_N)$.

Let $P_1(x) = \prod_{i=1}^N P(x_i)$ be the **independent model** (1st-order MaxEnt), whose entropy is the sum of individual neuron entropies:
$$S_1 = S[P_1] = \sum_{i=1}^N S[P(x_i)]$$
Let $S_N = S[P_{\text{true}}]$ be the true joint entropy of the population. The **total multi-information** is:
$$I_N = S_1 - S_N = D_{\text{KL}}\!\big(P_{\text{true}} \,\|\, P_1\big) \ge 0$$
$I_N$ measures the **total amount of correlation structure of all orders** (pairs, triplets, ..., $N$-tuples) in the population.

### Pairwise Multi-Information $I_2$ and Fraction Explained
Let $P_2$ be the **pairwise MaxEnt model** with entropy $S_2 = S[P_2]$. Because adding constraints can only reduce maximum entropy, we have the exact hierarchy:
$$S_1 \ge S_2 \ge S_N$$

Following Schneidman et al. (*Nature*, 2006), we define:
- **Pairwise multi-information:** $I_2 = S_1 - S_2 = D_{\text{KL}}(P_2 \| P_1)$ — the correlation structure captured by pairwise interactions.
- **Residual (higher-order) information:** $I_N - I_2 = S_2 - S_N = D_{\text{KL}}(P_{\text{true}} \| P_2)$ — the structure missed by the pairwise model (3rd order and above).
- **Fraction of multi-information explained:**
  $$\text{Fraction Explained} = \frac{I_2}{I_N} = \frac{S_1 - S_2}{S_1 - S_N} \in [0, 1]$$

> **Mini-example (3-neuron XOR with $p = 0.5$):** Let $x_1, x_2 \sim \text{Bernoulli}(0.5)$ independently and $x_3 = x_1 \oplus x_2$. Each neuron has marginal $0.5$ ($S_1 = 3$ bits), and every pair is independent ($\langle x_i x_j \rangle = 0.25$), so $P_2 = P_1$ ($S_2 = 3$ bits). Yet $x_3$ is deterministic given $(x_1, x_2)$, so $S_N = 2$ bits. Thus $I_N = 1$ bit, $I_2 = 0$ bits, and $I_2 / I_N = 0\%$—all correlation is purely 3rd-order.

---

## 5. MCMC, Gibbs Sampling, and Effective Sample Size

### Why MCMC?
For $N > 20$, we cannot enumerate all $2^N$ states to compute $Z$ or exact model marginals $\langle f_k \rangle_{\text{model}}$. **Markov Chain Monte Carlo (MCMC)** constructs a Markov chain whose stationary distribution is $P(x)$—relying *only* on ratios $P(x')/P(x) = \exp\big(E(x') - E(x)\big)$, where $Z$ cancels out.

### Single-Bit-Flip Metropolis-Hastings
From state $x$, pick a random neuron $i$ and propose flipping $x_i \to 1 - x_i$. Because only neuron $i$ changes, the energy difference is fast to compute ($O(N)$):
$$\Delta E = E(x') - E(x) = (1 - 2x_i)\!\left(h_i + \sum_{j \neq i} J_{ij} x_j\right)$$
Accept the flip with probability $\alpha = \min\!\big(1, e^{\Delta E}\big)$. This satisfies **detailed balance**: $P(x)T(x \to x') = P(x')T(x' \to x)$, guaranteeing convergence to $P(x)$.

### Gibbs Sampling
Gibbs sampling is a special case of MCMC that **always accepts** by drawing each neuron $x_i$ directly from its exact conditional distribution given all other neurons $x_{-i}$:
$$P(x_i = 1 \mid x_{-i}) = \frac{P(x_i = 1, x_{-i})}{P(x_i = 1, x_{-i}) + P(x_i = 0, x_{-i})} = \frac{1}{1 + \exp\!\left(-\big(h_i + \sum_{j \neq i} J_{ij} x_j\big)\right)} = \sigma\!\left(h_i + \sum_{j \neq i} J_{ij} x_j\right)$$
One **Gibbs sweep** updates all $N$ neurons (in random order), mixing much faster than single-bit-flip Metropolis-Hastings.

### Burn-in, Thinning, and Effective Sample Size ($M_{\text{eff}}$)
- **Burn-in:** Discard the first $B$ steps so the chain forgets its random initialization and reaches equilibrium.
- **Thinning (separation):** Keep every $s$-th sample to reduce correlation between saved states.
- **Autocorrelation & Effective Sample Size:** Consecutive MCMC samples are correlated. If $\rho(\tau)$ is the lag-$\tau$ autocorrelation of an observable $g(x)$, then $M$ correlated samples contain only as much statistical information as $M_{\text{eff}}$ independent samples:
  $$M_{\text{eff}} = \frac{M}{1 + 2\sum_{\tau=1}^{\infty} \rho(\tau)} = \frac{M}{\tau_{\text{int}}}$$
  where $\tau_{\text{int}} = 1 + 2\sum_{\tau=1}^{\infty}\rho(\tau)$ is the integrated autocorrelation time. Running many **independent parallel chains** (batched on GPU) dramatically boosts $M_{\text{eff}}$.

> **Mini-example:** If you collect $M = 10{,}000$ samples from a single chain whose lag autocorrelations give $\tau_{\text{int}} = 10$, then $M_{\text{eff}} = 1{,}000$—your true standard error is $\sqrt{10} \approx 3.16\times$ larger than a naive $1/\sqrt{M}$ formula claims.

---

## 6. Standard Deviation and Confidence Intervals of Model Predictions

### General Theory: Fisher Information & the Delta Method
Let $\hat{\boldsymbol{\theta}}$ be the Maximum Likelihood Estimator (MLE) learned from $M_{\text{data}}$ samples. By asymptotic MLE theory, $\hat{\boldsymbol{\theta}}$ is approximately Gaussian around the true $\boldsymbol{\theta}^*$:
$$\hat{\boldsymbol{\theta}} \approx \mathcal{N}\!\left(\boldsymbol{\theta}^*, \; \Sigma_{\boldsymbol{\theta}}\right), \qquad \Sigma_{\boldsymbol{\theta}} = \frac{1}{M_{\text{data}}} \, I(\boldsymbol{\theta})^{-1}$$
where $I(\boldsymbol{\theta}) = -\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}} \ln P(x \mid \boldsymbol{\theta})\big]$ is the **Fisher Information Matrix**.

For any smooth scalar prediction $\phi(\boldsymbol{\theta})$, the **Delta Method** (first-order Taylor expansion) propagates parameter covariance into prediction variance:
$$\text{Var}\!\big(\phi(\hat{\boldsymbol{\theta}})\big) \approx \nabla\phi(\hat{\boldsymbol{\theta}})^\top \, \Sigma_{\boldsymbol{\theta}} \, \nabla\phi(\hat{\boldsymbol{\theta}})$$

### Specifically in Our Pairwise MaxEnt Model
Everything simplifies remarkably cleanly in an exponential family:
1. **Fisher Information = Feature Covariance:**
   $$I(\boldsymbol{\theta}) = \nabla^2_{\boldsymbol{\theta}} \ln Z(\boldsymbol{\theta}) = \text{Cov}_{\text{model}}\!\big(f(x), f(x)\big)$$
   (Exact sum for $N \le 12$, or estimated from Gibbs samples for larger $N$, with a tiny ridge $\epsilon I$ for safe inversion.)
2. **Including MCMC training noise:** If the model was trained with $M_{\text{mcmc}}$ samples per step, the noise scale becomes $\left(\frac{1}{M_{\text{data}}} + \frac{1}{M_{\text{mcmc}}}\right)$:
   $$\Sigma_{\boldsymbol{\theta}} = \left(\frac{1}{M_{\text{data}}} + \frac{1}{M_{\text{mcmc}}}\right) I(\hat{\boldsymbol{\theta}})^{-1}$$
3. **Working in log-probability space** (so CIs stay strictly positive and symmetric on log-log plots!):
   Let $\phi(\boldsymbol{\theta}) = \ln P(x \mid \boldsymbol{\theta}) = \boldsymbol{\theta}^\top f(x) - \ln Z(\boldsymbol{\theta})$. Its gradient is simply the centered feature vector:
   $$g(x) \equiv \nabla_{\boldsymbol{\theta}} \ln P(x \mid \boldsymbol{\theta}) = f(x) - \langle f \rangle_{\text{model}}$$
   Applying the Delta Method:
   $$\sigma_{\ln P}(x) = \sqrt{g(x)^\top \, \Sigma_{\boldsymbol{\theta}} \, g(x)}$$
4. **Log-normal $(1-\alpha)$ Confidence Interval for $P(x)$** (with $z = 1.96$ for 95% CI, $z = 2.576$ for 99% CI):
   $$P(x) \in \left[\hat{P}(x)\, e^{-z\,\sigma_{\ln P}(x)}, \;\; \hat{P}(x)\, e^{+z\,\sigma_{\ln P}(x)}\right]$$

> **Intuition:** Notice $g(x) = f(x) - \langle f \rangle_{\text{model}}$. Typical patterns close to the mean have small $g(x)$ and **tight** error bars; rare/extreme patterns far from the mean have large $g(x)$ and **wide** error bars.

---

## 7. Blueprint for Training the Model (Conceptually & in Python)

### Conceptual Pipeline
1. **Represent parameters & energy:** Pack $(h_1, \dots, h_N, J_{12}, \dots, J_{N-1,N})$ into a 1D vector $\boldsymbol{\theta}$ of length $K = N + \binom{N}{2}$; form upper-triangular matrix $B$ so $E(x) = x^\top B x$.
2. **Compute empirical targets once:** Extract $\langle x_i \rangle_{\text{data}}$ and $\langle x_i x_j \rangle_{\text{data}}$ from the binary dataset $(M \times N)$.
3. **Choose exact vs. MCMC regime:**
   - $N \le 20$: Compute $\log Z$ via `logsumexp` over all $2^N$ states $\implies$ exact NLL and exact gradients via autograd.
   - $N > 20$: Run batched persistent Gibbs (or Metropolis) chains to estimate $\langle f \rangle_{\text{model}}$ and set $\nabla_{\boldsymbol{\theta}} \text{NLL} = \langle f \rangle_{\text{model}} - \langle f \rangle_{\text{data}}$ directly.
4. **Apply stopping criterion & optional L1 regularization:** Compute Bernoulli noise floor $\hat{\sigma}_k$; stop when all $|m_k^{\text{emp}} - m_k^{\text{model}}| \le \alpha \hat{\sigma}_k$.
5. **Evaluate:** Check marginal scatter ($y = x$), KL divergence, $I_2 / I_N$, and log-log pattern probabilities with Fisher+Delta CIs (and AIS for $Z$ when $N > 20$).

### Direct Line Quotes from Our Program (`pairwise_model.py`)

- **Vectorized energy $E(x) = x^\top B x$** (`pairwise_model.py`, lines 146–150):
```python
B = self.build_factors_mat()
energies = torch.einsum('bi,ij,bj->b', samples, B, samples)
```

- **Exact $\log Z$ and NLL forward pass** (`pairwise_model.py`, lines 163, 297–305):
```python
log_Z = torch.logsumexp(energies, dim=0)
# In forward():
mean_energies = torch.mean(energies)
log_probs_mean = mean_energies - log_Z
nll = -log_probs_mean
```

- **Batched Gibbs sweep** (`pairwise_model.py`, lines 608–614):
```python
for neuron_idx in neuron_order:
    i_energy = h[neuron_idx] + sampler_states @ J_sym[:, neuron_idx]
    probs = torch.sigmoid(i_energy)
    sampler_states[:, neuron_idx] = (
        torch.rand(n_chains, device=self.factors.device) < probs).to(self.factors.dtype)
```

- **MCMC training step, noise-floor stopping, and manual NLL gradient** (`pairwise_model.py`, lines 845–908):
```python
model_marginals = self.get_empirical_marginals(mcmc_samples)
errors = torch.abs(empirical_marginals - model_marginals)
current_stds = torch.sqrt(safe_marginals * (1 - safe_marginals) * (1.0 / n_samples + 1.0 / current_n_samples))
if torch.all(errors <= std_factor * current_stds):
    ... # increase batch size or break
ll_gradient = empirical_marginals - model_marginals
gradient = -ll_gradient  # negative log-likelihood gradient
self.factors.grad = gradient
optimizer.step()
```

- **Multi-information $I_2, I_N$** (`pairwise_model.py`, lines 1012–1013):
```python
I_N = S_1 - S_true   # Total correlation information of all orders
I_2 = S_1 - S_2      # Correlation information captured by 2nd-order model
```

- **Fisher Information + Delta Method CIs** (`pairwise_model.py`, lines 1071, 1095–1096, 1113–1125):
```python
fisher = torch.matmul(F_centered.T, F_centered * probs_all.unsqueeze(1))
noise_scale = (1.0 / m_data) + (1.0 / m_mcmc if m_mcmc is not None else 0.0)
sigma_theta = noise_scale * fisher_inv
quad = torch.sum((g_chunk @ sigma_theta) * g_chunk, dim=1)
ci_low = p_model * torch.exp(-z * sigma_log_p)
ci_high = p_model * torch.exp(z * sigma_log_p)
```

---

## 8. Annealed Importance Sampling (AIS) for $Z$ and Individual Probabilities

### The Goal
After training a large model ($N > 20$) with MCMC, we have $(\mathbf{h}, \mathbf{J})$ and can draw samples, but we still don't know $Z$—so we cannot compute individual pattern probabilities $P(x) = e^{E(x)}/Z$.

### General Principle of AIS (Neal, 2001; Salakhutdinov & Murray, 2008)
Suppose we want the ratio $Z_B / Z_A$ between a tractable base distribution $p_A(x) = p_A^*(x)/Z_A$ (easy to sample) and an intractable target $p_B(x) = p_B^*(x)/Z_B$ (where we only know the unnormalized $p_B^*(x)$).

In naive **importance sampling**, $Z_B / Z_A = \mathbb{E}_{x \sim p_A}\!\big[p_B^*(x)/p_A^*(x)\big]$. In high dimensions, $p_A$ and $p_B$ barely overlap, so almost all weights are $\approx 0$ and a few lucky samples dominate (huge variance).

**AIS** fixes this by constructing a sequence of $K+1$ intermediate distributions $p_0, p_1, \dots, p_K$ bridging $p_0 = p_A$ to $p_K = p_B$, where $p_k(x) = p_k^*(x)/Z_k$. A general way to build this bridge is geometric interpolation with $0 = \beta_0 < \beta_1 < \dots < \beta_K = 1$:
$$p_k^*(x) = p_A^*(x)^{1 - \beta_k} \, p_B^*(x)^{\beta_k}$$

For each independent trajectory $r = 1, \dots, R$:
1. **Sample & evolve through the bridge:**
   - Draw $v_1 \sim p_0$ directly.
   - For $k = 1, \dots, K-1$, draw $v_{k+1}$ given $v_k$ using an MCMC transition kernel $T_k$ (e.g., Gibbs or Metropolis) that leaves $p_k$ invariant.
2. **Compute the importance weight** as the telescoping product of unnormalized ratios:
   $$w^{(r)} = \frac{p_1^*(v_1)}{p_0^*(v_1)} \cdot \frac{p_2^*(v_2)}{p_1^*(v_2)} \cdots \frac{p_K^*(v_K)}{p_{K-1}^*(v_K)}$$
3. **Estimate the ratio:** $\widehat{Z_B / Z_A} = \frac{1}{R}\sum_{r=1}^R w^{(r)}$.

**Why each step updates the weight *before* running $T_k$ (and why it is unbiased):** Look at a single step $k-1 \to k$. If $v_k$ is drawn from $p_{k-1}(x) = p_{k-1}^*(x)/Z_{k-1}$, then:
$$\mathbb{E}_{v_k \sim p_{k-1}}\!\left[\frac{p_k^*(v_k)}{p_{k-1}^*(v_k)}\right] = \sum_x \frac{p_{k-1}^*(x)}{Z_{k-1}} \cdot \frac{p_k^*(x)}{p_{k-1}^*(x)} = \frac{Z_k}{Z_{k-1}}$$
Each factor $\frac{p_k^*(v_k)}{p_{k-1}^*(v_k)}$ measures one tiny ratio $\frac{Z_k}{Z_{k-1}}$—which only holds while $v_k$ is distributed according to $p_{k-1}$. Only *after* recording that weight do we run $T_k$ to move $v_{k+1}$ into $p_k$ for the next step. Across the full path $(v_1, \dots, v_K)$ (with each $T_k$ preserving $p_k$), $\mathbb{E}[w^{(r)}]$ telescopes cleanly to $\frac{Z_1}{Z_0}\frac{Z_2}{Z_1}\cdots\frac{Z_K}{Z_{K-1}} = \frac{Z_B}{Z_A}$ for *any* $K \ge 1$.

### Specializing to Our Pairwise MaxEnt Model
We set $p_B^*(x) = e^{E(x)}$ ($Z_B = Z$) and choose $p_A$ to be the **true independent MaxEnt model** ($J = 0$, $h_i^{\text{ind}} = \ln \frac{\langle x_i \rangle_{\text{data}}}{1 - \langle x_i \rangle_{\text{data}}}$):
$$p_A^*(x) = e^{E_0(x)}, \qquad E_0(x) = \sum_{i=1}^N h_i^{\text{ind}} x_i \implies Z_0 = \prod_{i=1}^N \big(1 + e^{h_i^{\text{ind}}}\big)$$
*(Note: Why $h_i^{\text{ind}}$ rather than the pairwise model's $h_i$? Because turning on $J_{ij}$ shifts the means $\langle x_i \rangle$, so the pairwise $h_i$ compensates for $J$ and differs from $h_i^{\text{ind}}$. Any $p_A$ gives an unbiased $\hat{Z}$, but using $h_i^{\text{ind}}$ ensures $p_A$ already matches the data's firing rates, giving larger overlap with $p_B$ and lower AIS variance.)*

Under $p_k^*(x) = e^{E_k(x)}$, geometric interpolation becomes linear interpolation of energies:
$$E_k(x) = (1 - \beta_k)E_0(x) + \beta_k E(x)$$
and the product of ratios turns into a numerically stable sum in **log-space**:
- Draw $v_1 \sim p_0$ (independent coin flips with $p_i = \sigma(h_i^{\text{ind}})$).
- For $k = 1, \dots, K$:
  - Add $\ln \frac{p_k^*(v_k)}{p_{k-1}^*(v_k)} = E_k(v_k) - E_{k-1}(v_k) = (\beta_k - \beta_{k-1})\big(E(v_k) - E_0(v_k)\big)$ to $\ln w^{(r)}$.
  - If $k < K$, run one or more Gibbs sweeps targeting $p_k$ to get $v_{k+1}$.
- Finally:
  $$\hat{Z} = Z_0 \cdot \frac{1}{R}\sum_{r=1}^R w^{(r)}, \qquad \hat{P}(x) = \frac{e^{E(x)}}{\hat{Z}}$$

### Confidence & Diagnostics
- **Unbiasedness:** $\mathbb{E}[\hat{Z}] = Z$ for any $K \ge 1$.
- **Standard error of $\ln \hat{Z}$ (and every $\ln \hat{P}(x)$):** Across $R$ independent chains with sample mean $\bar{W}$ and std $s_W$:
  $$\text{SE}(\ln \hat{Z}) \approx \frac{s_W}{\bar{W}\sqrt{R}}$$
- **Weight Effective Sample Size:**
  $$\text{ESS}_W = \frac{1}{\sum_r p_r^2} = \frac{(\sum_r W^{(r)})^2}{\sum_r (W^{(r)})^2} = \frac{R}{1 + \text{Var}(W)/\bar{W}^2} \in [1, R]$$
  where $p_r = W^{(r)} / \sum_j W^{(j)}$. Equivalently, $\text{ESS}_W$ measures the relative variance of the weights directly: it equals $R$ when all weights are equal ($\text{Var}(W) = 0$) and $1$ when a single chain dominates. If $\text{ESS}_W \ll R$, increase $K$.
- **Bidirectional Sandwich (Grosse et al., 2015):** Forward AIS ($P_0 \to P$) gives a stochastic lower bound on $\ln Z$; Reverse AIS ($P \to P_0$, starting from equilibrated Gibbs samples) gives a stochastic upper bound. When both agree, $\hat{Z}$ has converged.

> **Mini-example:** With $R = 200$ chains, $K = 500$ $\beta$-steps, suppose $\bar{W} = 10.0$ and $s_W = 1.4$. Then $\text{SE}(\ln \hat{Z}) \approx \frac{1.4}{10.0\sqrt{200}} \approx 0.01$, meaning $\hat{Z}$ (and every $\hat{P}(x)$) is accurate to within $\approx \pm 2\%$ (95% CI).

---
---

# חלק ב': עברית

## 1. מודלי אנטרופיה מקסימלית והתפלגות בולצמן

### הבעיה
עבור $N$ נוירונים בינאריים, מצב אוכלוסייה שלם $x = (x_1, \dots, x_N) \in \{0, 1\}^N$ יכול לקבל $2^N$ קונפיגורציות אפשריות. שערוך ישיר של $P(x)$ ע"י ספירת דפוסים דורש הרבה יותר מ־$2^N$ דוגמאות — בלתי אפשרי כבר ב־$N = 30$ ($2^{30} \approx 10^9$).

במקום זאת, מודדים קבוצה קטנה של סטטיסטיקות אמפיריות אמינות — תוחלות של פיצ'רים $\langle f_k(x) \rangle_{\text{data}}$ (קצבי ירי $\langle x_i \rangle$ וירי משותף בזוגות $\langle x_i x_j \rangle$) — ושואלים: **מבין כל ההתפלגויות שמתאימות למדידות האלה, איזו התפלגות מניחה הכי מעט הנחות נוספות?**

### גזירת נוסחת בולצמן בעזרת כופלי לגראנז'
עקרון האנטרופיה המקסימלית (Jaynes, 1957; Schneidman et al., 2006) בוחר את $P(x)$ שממקסמת את אנטרופיית שאנון:
$$S[P] = -\sum_{x \in \{0,1\}^N} P(x) \ln P(x)$$
תחת האילוצים:
1. נירמול: $\sum_x P(x) = 1$,
2. שימור הפיצ'רים: $\sum_x P(x)\, f_k(x) = \langle f_k \rangle_{\text{data}}$ לכל $k = 1, \dots, K$.

נבנה את הלגראנז'יאן עם כופלים $\lambda_0$ ו־$\boldsymbol{\theta} = (\theta_1, \dots, \theta_K)$:
$$\mathcal{J}[P] = -\sum_x P(x)\ln P(x) + \lambda_0\!\left(\sum_x P(x) - 1\right) + \sum_{k=1}^K \theta_k \!\left(\sum_x P(x) f_k(x) - \langle f_k \rangle_{\text{data}}\right)$$

נגזור לפי $P(x)$ ונשווה לאפס:
$$\frac{\partial \mathcal{J}}{\partial P(x)} = -\ln P(x) - 1 + \lambda_0 + \sum_{k=1}^K \theta_k f_k(x) = 0$$

נבודד את $P(x)$:
$$P(x) = \exp(\lambda_0 - 1) \exp\!\left(\sum_{k=1}^K \theta_k f_k(x)\right) = \frac{1}{Z} \exp\!\big(E(x)\big)$$

### מבנה המודל, אנרגיה ופונקציית החלוקה
ב**מודל הזוגי (pairwise)**, הפיצ'רים הם $f(x) = \big(x_1, \dots, x_N,\; x_1 x_2, \dots, x_{N-1}x_N\big)$ והכופלים הם $\boldsymbol{\theta} = (\mathbf{h}, \mathbf{J})$:

- **אנרגיה (ציון / לוג-משקל לא מנורמל):**
  $$E(x) = \sum_{i=1}^N h_i x_i + \sum_{i < j} J_{ij} x_i x_j = x^\top B x$$
  כאשר $B$ היא מטריצה משולשית עליונה עם $h_i$ על האלכסון ו־$J_{ij}$ מעליו (כי $x_i^2 = x_i$ עבור $x_i \in \{0,1\}$).
  - $h_i$ קובע את נטיית הירי העצמית של נוירון $i$.
  - $J_{ij}$ קובע את האינטראקציה הישירה בין נוירון $i$ לנוירון $j$ ($J_{ij} > 0$: מעודד ירי משותף; $J_{ij} < 0$: מדכא ירי משותף).
  - במוסכמת ה**סימן החיובי** $P(x) = e^{E(x)}/Z$, **אנרגיה $E(x)$ גבוהה יותר פירושה הסתברות גבוהה יותר**.

- **פונקציית החלוקה (קבוע הנירמול):**
  $$Z(\mathbf{h}, \mathbf{J}) = \sum_{x \in \{0,1\}^N} \exp\!\big(E(x)\big)$$
  מעבר להבטחת $\sum_x P(x) = 1$, הפונקציה $\ln Z$ משמשת כ**פונקציה יוצרת מומנטים/קומולנטים**:
  $$\frac{\partial \ln Z}{\partial \theta_k} = \frac{1}{Z} \sum_x f_k(x) e^{E(x)} = \langle f_k \rangle_{\text{model}}, \qquad \frac{\partial^2 \ln Z}{\partial \theta_k \partial \theta_\ell} = \text{Cov}_{\text{model}}\big(f_k, f_\ell\big)$$

> **דוגמה קצרה ($N=2$):** עבור $h_1 = h_2 = -1$ ו־$J_{12} = 2$, ארבעת המצבים מקבלים אנרגיות $E(00) = 0$, $E(10) = -1$, $E(01) = -1$, $E(11) = -1 - 1 + 2 = 0$. לכן $Z = 1 + e^{-1} + e^{-1} + 1 \approx 2.736$, ומתקבל $P(11) = P(00) \approx 0.365$ לעומת $P(10) = P(01) \approx 0.135$. הצימוד החיובי $J_{12} = 2$ גורם לנוירונים להעדיף להיות מסונכרנים (שניהם יורים או שניהם שקטים).

---

## 2. למה מיקסום לוג-נראות משמר בדיוק את הפיצ'רים והשוליים

### הגישה הבייסיאנית / ביאלק (כפי שמופיע ב־`drafts.lyx`)
נניח שצפינו ב־$M$ דוגמאות בלתי-תלויות ושווה-התפלגות $\{x^{(1)}, \dots, x^{(M)}\}$, ואנו מחפשים את הפרמטרים $(\mathbf{h}, \mathbf{J})$ הסבירים ביותר בהינתן הדאטה. לפי חוק בייס:
$$P\!\left(\mathbf{h}, \mathbf{J} \mid \{x^{(m)}\}\right) = \frac{P(\mathbf{h}, \mathbf{J}) \, P\!\left(\{x^{(m)}\} \mid \mathbf{h}, \mathbf{J}\right)}{P\!\left(\{x^{(m)}\}\right)}$$

נציב את הסתברות בולצמן למכפלת $M$ דוגמאות בלתי-תלויות:
$$\begin{aligned}
P\!\left(\{x^{(m)}\} \mid \mathbf{h}, \mathbf{J}\right)
&= \prod_{m=1}^M \frac{1}{Z} \exp\!\left(\sum_i h_i x_i^{(m)} + \sum_{i<j} J_{ij} x_i^{(m)} x_j^{(m)}\right) \\
&= \frac{1}{Z^M} \exp\!\left(M \sum_i h_i \langle x_i \rangle_{\text{data}} + M \sum_{i<j} J_{ij} \langle x_i x_j \rangle_{\text{data}}\right)
\end{aligned}$$

ניקח לוגריתם טבעי ונחלק ב־$M$:
$$\frac{1}{M}\ln P\!\left(\mathbf{h}, \mathbf{J} \mid \{x^{(m)}\}\right) = \underbrace{\frac{\ln P(\mathbf{h}, \mathbf{J}) - \ln P(\{x^{(m)}\})}{M}}_{\text{קבוע לפריור אחיד (או שואף ל־}0\text{ כש־}M\to\infty\text{)}} + \underbrace{\sum_i h_i \langle x_i \rangle_{\text{data}} + \sum_{i<j} J_{ij} \langle x_i x_j \rangle_{\text{data}} - \ln Z(\mathbf{h}, \mathbf{J})}_{\mathcal{L}(\mathbf{h}, \mathbf{J}) \;=\; \frac{1}{M}\sum_{m=1}^M \ln P(x^{(m)} \mid \mathbf{h}, \mathbf{J})}$$

מכאן נובעות שתי עובדות מרכזיות:
1. **סטטיסטיקות מספיקות:** ממוצע הלוג-נראות $\mathcal{L}(\mathbf{h}, \mathbf{J})$ תלוי בכל הדאטה *אך ורק* דרך השוליים האמפיריים $\langle x_i \rangle_{\text{data}}$ ו־$\langle x_i x_j \rangle_{\text{data}}$.
2. **נקודת קיצון = התאמה מדויקת של השוליים:** נגזור את $\mathcal{L}$ לפי פרמטר $\theta_k$ (תוך שימוש ב־$\frac{\partial \ln Z}{\partial \theta_k} = \langle f_k \rangle_{\text{model}}$):
   $$\frac{\partial \mathcal{L}}{\partial \theta_k} = \langle f_k \rangle_{\text{data}} - \langle f_k \rangle_{\text{model}} = 0 \iff \langle f_k \rangle_{\text{model}} = \langle f_k \rangle_{\text{data}}$$

באופן שקול, מזעור ה־Negative Log-Likelihood ($\text{NLL} = -\mathcal{L}$) שקול למזעור $D_{\text{KL}}(P_{\text{data}} \| P_{\text{model}})$, כי $\text{NLL} = S[P_{\text{data}}] + D_{\text{KL}}(P_{\text{data}} \| P_{\text{model}})$. בנוסף, ההסיאן של $\text{NLL}$ הוא:
$$\nabla^2_{\boldsymbol{\theta}} \text{NLL}(\boldsymbol{\theta}) = \nabla^2_{\boldsymbol{\theta}} \ln Z(\boldsymbol{\theta}) = \text{Cov}_{\text{model}}(f) \succeq 0$$
כיוון שמטריצת שונות משותפת היא תמיד אי-שלילית מוגדרת, **פונקציית ה־NLL היא קמורה** — אין מינימום מקומי שגוי, וירידה בגרדיאנט מתכנסת להתפלגות היחידה שמשמרת את כל הפיצ'רים האמפיריים.

> **דוגמה קצרה ($N=1$):** לנוירון יחיד עם קצב ירי אמפירי $p$, מתקיים $Z(h) = 1 + e^h$ ו־$\mathcal{L}(h) = hp - \ln(1+e^h)$. השוואת הנגזרת לאפס נותנת $p - \frac{e^h}{1+e^h} = 0$, כלומר $\langle x_1 \rangle_{\text{model}} = p$ ו־$h^* = \ln\frac{p}{1-p}$.

---

## 3. קביעת תנאי עצירה לאימון ב־SGD

### העיקרון הכללי: עצירה ברצפת הרעש הסטטיסטי
נניח שמאמנים מודל הסתברותי כלשהו כדי להתאים ממוצעים אמפיריים של פיצ'רים $\bar{f}_k = \frac{1}{M}\sum_{m=1}^M f_k(x^{(m)})$ המחושבים מתוך $M$ דוגמאות בלתי-תלויות. מכיוון ש־$M$ סופי, כל $\bar{f}_k$ הוא שערוך רועש של התוחלת האמיתית $\mu_k = \mathbb{E}[f_k(x)]$.

עבור **כל** משתנה מקרי $f_k(x)$ בעל שונות $\text{Var}(f_k)$, השונות וסטיית התקן (Standard Error) של ממוצע המדגם על פני $M$ דגימות בלתי-תלויות הן:
$$\text{Var}(\bar{f}_k) = \frac{1}{M^2}\sum_{m=1}^M \text{Var}\!\big(f_k(x^{(m)})\big) = \frac{\text{Var}(f_k)}{M} \implies \sigma_k = \sqrt{\frac{\text{Var}(f_k)}{M}}$$
(באופן כללי משערכים את $\text{Var}(f_k)$ ע"י שונות המדגם $s_k^2 = \frac{1}{M-1}\sum_{m=1}^M (f_k(x^{(m)}) - \bar{f}_k)^2$.)

**תנאי העצירה הכללי:** ברגע שתחזית המודל $\langle f_k \rangle_{\text{model}}$ נכנסת לטווח של $\sim 1\,\sigma_k$ סביב $\bar{f}_k$, הפער שנותר אינו ניתן להבחנה מרעש דגימה אקראי — ייתכן שאנחנו כבר *קרובים יותר* ל־$\mu_k$ האמיתי מאשר $\bar{f}_k$ עצמו! המשך אימון עד שגיאה $0$ מבזבז חישוב ו**עושה התאמת יתר (overfitting) לרעש**. לכן עוצרים כשלכל פיצ'ר מתקיים:
$$\left|\bar{f}_k - \langle f_k \rangle_{\text{model}}\right| \le \alpha \, \sigma_k \qquad (\text{עבור } \alpha \in (0, 1])$$

### התמחות למודל הזוגי הבינארי שלנו
עבור נוירונים בינאריים $x_i \in \{0,1\}$, כל פיצ'ר $f_k(x)$ (בין אם $x_i$ ובין אם $x_i x_j$) מקבל רק $0$ או $1$ — הוא **משתנה מקרי ברנולי** עם הסתברות הצלחה אמיתית $p_k$ ושונות מדויקת $\text{Var}(f_k) = p_k(1 - p_k)$. הצבה בנוסחה הכללית נותנת:
$$\sigma_k^{\text{data}} = \sqrt{\frac{p_k(1 - p_k)}{M}}$$

### הצבת $m_k^{\text{emp}}$ במקום $p_k$ האמיתי (מתי זה עובד, מתי לא ומה ההשפעה)
מכיוון ש־$p_k$ האמיתי אינו ידוע, מציבים במקומו את השולי האמפירי $m_k^{\text{emp}} = \bar{f}_k$:
$$\hat{\sigma}_k^{\text{data}} = \sqrt{\frac{m_k^{\text{emp}}\big(1 - m_k^{\text{emp}}\big)}{M}}$$

- **למה זה תקף (בתחום הטיפוסי):** לפי חוק המספרים הגדולים $m_k^{\text{emp}} = p_k + O(1/\sqrt{M})$. בנוסף, הפונקציה $\sqrt{p(1-p)}$ חלקה ושטוחה רחוק מ־$0$ ומ־$1$, כך ששגיאה קטנה בשערוך $p_k$ כמעט אינה משנה את $\hat{\sigma}_k^{\text{data}}$.
- **מתי זה נכשל (אירועים נדירים / $M$ קטן, בערך כש־$M p_k \lesssim 5$):**
  - אם נוירון או זוג מעולם לא ירו במדגם ($m_k^{\text{emp}} = 0$) או תמיד ירו ($m_k^{\text{emp}} = 1$), ההצבה נותנת **$\hat{\sigma}_k^{\text{data}} = 0$** (ובאופן כללי, *ממעיטה מאוד* בערך $\sigma_k$ האמיתי כשנצפו רק אירוע אחד או שניים).
  - **ההשפעה על האימון:** כש־$\hat{\sigma}_k = 0$, תנאי העצירה $|m_k^{\text{emp}} - m_k^{\text{model}}| \le \alpha \hat{\sigma}_k$ הופך ל**בלתי אפשרי להשגה** (כי בהתפלגות בולצמן ההסתברות תמיד חיובית ממש, $m_k^{\text{model}} > 0$). כתוצאה מכך SGD ממשיך לרוץ, דוחף את הפרמטר המתאים $h_i$ או $J_{ij} \to \pm\infty$, וגורם להתאמת יתר קשה על פיצ'רים נדירים.
  - **הפתרון (כפי שממומש ב־`pairwise_model.py`):** חוסמים (clamp) את $m_k^{\text{emp}}$ לטווח $[\frac{1}{M}, 1 - \frac{1}{M}]$ (או משתמשים בהחלקת לפלס $\frac{k+1}{M+2}$), מה שמבטיח רצפת רעש חיובית $\hat{\sigma}_k \gtrsim \frac{1}{M}$.

### כללי העצירה: אימון מדויק מול אימון MCMC
1. **אימון מדויק (`train_regularized`):** רק לדאטה יש רעש דגימה. עוצרים כאשר $\forall k,\; |m_k^{\text{emp}} - m_k^{\text{model}}| \le \alpha \, \hat{\sigma}_k^{\text{data}}$.
   *(חלופת $\chi^2$ גלובלית: עוצרים כש־$\sum_{k=1}^K \left(\frac{m_k^{\text{emp}} - m_k^{\text{model}}}{\hat{\sigma}_k}\right)^2 \le \alpha K$.)*

2. **אימון MCMC (`train_mcmc`):** כעת גם $m_k^{\text{model}}$ הוא ממוצע מדגם של $M_{\text{mcmc}}$ דגימות בינאריות. כיוון שדאטה ודגימות MCMC בלתי-תלויים, **השונויות מתחברות**:
   $$\text{Var}\!\left(m_k^{\text{emp}} - m_k^{\text{model}}\right) = \text{Var}\!\left(m_k^{\text{emp}}\right) + \text{Var}\!\left(m_k^{\text{model}}\right) \approx m_k^{\text{emp}}(1 - m_k^{\text{emp}})\left(\frac{1}{M} + \frac{1}{M_{\text{mcmc}}}\right)$$
   ומקבלים את רצפת הרעש המשולבת:
   $$\hat{\sigma}_k^{\text{total}} = \sqrt{m_k^{\text{emp}}\big(1 - m_k^{\text{emp}}\big)\left(\frac{1}{M} + \frac{1}{M_{\text{mcmc}}}\right)}$$
   עוצרים ברגע ש־$|m_k^{\text{emp}} - m_k^{\text{model}}| \le \alpha \, \hat{\sigma}_k^{\text{total}}$ לכל $k$ (בגודל הדגימה המלא $M_{\text{mcmc}}$).

> **דוגמה קצרה:** עבור $M = 1{,}000$ דוגמאות ו־$m_k^{\text{emp}} = 0.2$, נקבל $\hat{\sigma}_k^{\text{data}} = \sqrt{0.2 \cdot 0.8 / 1000} \approx 0.0126$. עם $M_{\text{mcmc}} = 5{,}000$, מקבלים $\hat{\sigma}_k^{\text{total}} \approx 0.0139$. לעומת זאת, אם זוג מעולם לא ירה יחד ($m_k^{\text{emp}} = 0$), החסימה ל־$1/M = 0.001$ נותנת $\hat{\sigma}_k^{\text{data}} \approx 0.001$ במקום $0$ ומונעת מ־$J_{ij} \to -\infty$.

---

## 4. אנטרופיה, מידע הדדי (Mutual Information) ורב-מידע (Multi-Information: $I_2, I_N$)

### אנטרופיה
**אנטרופיית שאנון** של התפלגות בדידה $P(x)$ מודדת את אי-הוודאות הממוצעת (ב־nats עם $\ln$, או בביטים עם $\log_2$):
$$S[P] = -\sum_x P(x) \ln P(x)$$
משתנה דטרמיניסטי הוא בעל $S = 0$; התפלגות אחידה על $2^N$ מצבים מקבלת את האנטרופיה המקסימלית $S = N \ln 2$.

### מידע הדדי — Mutual Information (שני משתנים)
עבור שני משתנים מקריים $X$ ו־$Y$, ה**מידע ההדדי** מודד כמה ידיעת משתנה אחד מקטינה את אי-הוודאות על השני — ובאופן שקול, עד כמה ההתפלגות המשותפת $P(X,Y)$ רחוקה מהתפלגות בלתי-תלויה $P(X)P(Y)$:
$$I(X; Y) = S[P(X)] + S[P(Y)] - S[P(X, Y)] = D_{\text{KL}}\!\big(P(X, Y) \,\|\, P(X)P(Y)\big) \ge 0$$
ומתאפס אם ורק אם $X$ ו־$Y$ בלתי-תלויים.

### רב-מידע — Multi-Information (הכללה ל־$N$ משתנים)
**רב-מידע** (Multi-Information / Total Correlation) מכליל את המידע ההדדי משני משתנים לאוכלוסייה שלמה של $N$ נוירונים $x = (x_1, \dots, x_N)$.

נסמן ב־$P_1(x) = \prod_{i=1}^N P(x_i)$ את ה**מודל הבלתי-תלוי** (אנטרופיה מקסימלית מסדר ראשון), שהאנטרופיה שלו היא סכום האנטרופיות הבודדות:
$$S_1 = S[P_1] = \sum_{i=1}^N S[P(x_i)]$$
ונסמן ב־$S_N = S[P_{\text{true}}]$ את האנטרופיה המשותפת האמיתית. ה**רב-מידע הכולל** הוא:
$$I_N = S_1 - S_N = D_{\text{KL}}\!\big(P_{\text{true}} \,\|\, P_1\big) \ge 0$$
$I_N$ מודד את **סך כל מבנה הקורלציות מכל הסדרים** (זוגות, שלשות, ..., $N$-יות) באוכלוסייה.

### רב-מידע זוגי $I_2$ ואחוז המידע המוסבר
נסמן ב־$P_2$ את המודל הזוגי עם אנטרופיה $S_2 = S[P_2]$. הוספת אילוצים יכולה רק להקטין את האנטרופיה המקסימלית, ולכן מתקיים תמיד:
$$S_1 \ge S_2 \ge S_N$$

לפי Schneidman et al. (*Nature*, 2006):
- **רב-מידע זוגי:** $I_2 = S_1 - S_2 = D_{\text{KL}}(P_2 \| P_1)$ — הקורלציות שנתפסו ע"י המודל הזוגי.
- **שארית מסדרים גבוהים:** $I_N - I_2 = S_2 - S_N = D_{\text{KL}}(P_{\text{true}} \| P_2)$ — המבנה שהמודל הזוגי פספס (סדר 3 ומעלה).
- **אחוז הרב-מידע המוסבר:**
  $$\text{Fraction Explained} = \frac{I_2}{I_N} = \frac{S_1 - S_2}{S_1 - S_N} \in [0, 1]$$

> **דוגמה קצרה (XOR של 3 נוירונים עם $p = 0.5$):** יהיו $x_1, x_2 \sim \text{Bernoulli}(0.5)$ בלתי-תלויים ו־$x_3 = x_1 \oplus x_2$. לכל נוירון ממוצע $0.5$ ($S_1 = 3$ ביטים), וכל זוג בלתי-תלוי ($\langle x_i x_j \rangle = 0.25$), ולכן $P_2 = P_1$ ($S_2 = 3$ ביטים). אך $x_3$ נקבע לחלוטין ע"י $(x_1, x_2)$, כך ש־$S_N = 2$ ביטים. נקבל $I_N = 1$ ביט, $I_2 = 0$, ו־$I_2 / I_N = 0\%$ — כל הקורלציה היא מסדר שלישי טהור.

---

## 5. תהליכי MCMC, דגימת גיבס (Gibbs), וגודל מדגם אפקטיבי

### למה צריך MCMC?
עבור $N > 20$ אי אפשר לסכום $2^N$ מצבים כדי לחשב $Z$ או שוליים מדויקים $\langle f_k \rangle_{\text{model}}$. שיטות **MCMC** בונות שרשרת מרקוב שההתפלגות הסטציונרית שלה היא $P(x)$ — תוך שימוש *רק* ביחסים $P(x')/P(x) = \exp\big(E(x') - E(x)\big)$, שבהם $Z$ מצטמצם.

### מטרופוליס-הייסטינגס עם היפוך ביט יחיד
ממצב $x$, בוחרים נוירון אקראי $i$ ומציעים להפוך אותו $x_i \to 1 - x_i$. כיוון שרק נוירון $i$ משתנה, הפרש האנרגיה מהיר לחישוב ($O(N)$):
$$\Delta E = E(x') - E(x) = (1 - 2x_i)\!\left(h_i + \sum_{j \neq i} J_{ij} x_j\right)$$
מקבלים את ההיפוך בהסתברות $\alpha = \min\!\big(1, e^{\Delta E}\big)$. כלל זה מקיים **איזון מפורט (Detailed Balance)**: $P(x)T(x \to x') = P(x')T(x' \to x)$, מה שמבטיח התכנסות ל־$P(x)$.

### דגימת גיבס (Gibbs Sampling)
דגימת גיבס היא מקרה פרטי של MCMC שבו **תמיד מקבלים** את המעבר, כי דוגמים כל נוירון $x_i$ ישירות מהתפלגותו המותנית המדויקת בהינתן שאר הנוירונים $x_{-i}$:
$$P(x_i = 1 \mid x_{-i}) = \frac{P(x_i = 1, x_{-i})}{P(x_i = 1, x_{-i}) + P(x_i = 0, x_{-i})} = \frac{1}{1 + \exp\!\left(-\big(h_i + \sum_{j \neq i} J_{ij} x_j\big)\right)} = \sigma\!\left(h_i + \sum_{j \neq i} J_{ij} x_j\right)$$
**סריקת גיבס (sweep)** אחת מעדכנת את כל $N$ הנוירונים (בסדר אקראי), ולכן מתערבבת הרבה יותר מהר מהיפוך ביט יחיד.

### Burn-in, Thinning וגודל מדגם אפקטיבי ($M_{\text{eff}}$)
- **Burn-in:** זורקים את $B$ הצעדים הראשונים כדי שהשרשרת תשכח את האתחול האקראי ותגיע לשיווי משקל.
- **Thinning (הפרדה):** שומרים רק כל דגימה $s$-ית כדי להקטין תלות בין דגימות סמוכות.
- **אוטוקורלציה וגודל מדגם אפקטיבי:** דגימות MCMC עוקבות הן בעלות קורלציה. אם $\rho(\tau)$ היא האוטוקורלציה בהשהיה $\tau$ של גודל כלשהו $g(x)$, אז $M$ דגימות תלויות שקולות סטטיסטית רק ל־$M_{\text{eff}}$ דגימות בלתי-תלויות:
  $$M_{\text{eff}} = \frac{M}{1 + 2\sum_{\tau=1}^{\infty} \rho(\tau)} = \frac{M}{\tau_{\text{int}}}$$
  כאשר $\tau_{\text{int}}$ הוא זמן האוטוקורלציה האינטגרלי. הרצת **שרשראות רבות במקביל** (batched על GPU) מגדילה משמעותית את $M_{\text{eff}}$.

> **דוגמה קצרה:** אם אספנו $M = 10{,}000$ דוגמאות משרשרת אחת שבה $\tau_{\text{int}} = 10$, אז $M_{\text{eff}} = 1{,}000$ — שגיאת התקן האמיתית גדולה פי $\sqrt{10} \approx 3.16$ ממה שנוסחת $1/\sqrt{M}$ תמימה טוענת.

---

## 6. סטיית תקן ורווחי סמך (CI) לתחזיות המודל

### התיאוריה הכללית: מטריצת המידע של פישר ושיטת הדלתא
יהי $\hat{\boldsymbol{\theta}}$ אומד הנראות המקסימלית (MLE) מ־$M_{\text{data}}$ דוגמאות. לפי תיאוריית MLE אסימפטוטית, $\hat{\boldsymbol{\theta}}$ מתפלג בקירוב נורמלית סביב הפרמטר האמיתי $\boldsymbol{\theta}^*$:
$$\hat{\boldsymbol{\theta}} \approx \mathcal{N}\!\left(\boldsymbol{\theta}^*, \; \Sigma_{\boldsymbol{\theta}}\right), \qquad \Sigma_{\boldsymbol{\theta}} = \frac{1}{M_{\text{data}}} \, I(\boldsymbol{\theta})^{-1}$$
כאשר $I(\boldsymbol{\theta}) = -\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}} \ln P(x \mid \boldsymbol{\theta})\big]$ היא **מטריצת המידע של פישר (Fisher Information Matrix)**.

לכל תחזית חלקה $\phi(\boldsymbol{\theta})$, **שיטת הדלתא (Delta Method)** (פיתוח טיילור מסדר ראשון) מעבירה את אי-הוודאות בפרמטרים אל השונות של התחזית:
$$\text{Var}\!\big(\phi(\hat{\boldsymbol{\theta}})\big) \approx \nabla\phi(\hat{\boldsymbol{\theta}})^\top \, \Sigma_{\boldsymbol{\theta}} \, \nabla\phi(\hat{\boldsymbol{\theta}})$$

### ספציפית במודל הזוגי שלנו
במשפחה המעריכית הכול מתפשט בצורה אלגנטית במיוחד:
1. **מטריצת פישר = מטריצת השונות המשותפת של הפיצ'רים:**
   $$I(\boldsymbol{\theta}) = \nabla^2_{\boldsymbol{\theta}} \ln Z(\boldsymbol{\theta}) = \text{Cov}_{\text{model}}\!\big(f(x), f(x)\big)$$
   (חישוב מדויק ל־$N \le 12$, או שערוך מדגימות גיבס ל־$N$ גדול יותר, בתוספת רכיב אלכסוני זעיר $\epsilon I$ להפיכות בטוחה.)
2. **שילוב רעש אימון MCMC:** אם אימנו ב־MCMC עם $M_{\text{mcmc}}$ דוגמאות לצעד, סקאלת הרעש היא $\left(\frac{1}{M_{\text{data}}} + \frac{1}{M_{\text{mcmc}}}\right)$:
   $$\Sigma_{\boldsymbol{\theta}} = \left(\frac{1}{M_{\text{data}}} + \frac{1}{M_{\text{mcmc}}}\right) I(\hat{\boldsymbol{\theta}})^{-1}$$
3. **עבודה במרחב לוג-הסתברות** (כך שרווחי הסמך תמיד חיוביים וסימטריים על גרף לוג-לוג):
   נסמן $\phi(\boldsymbol{\theta}) = \ln P(x \mid \boldsymbol{\theta}) = \boldsymbol{\theta}^\top f(x) - \ln Z(\boldsymbol{\theta})$. הגרדיאנט שלה הוא פשוט וקטור הפיצ'רים הממורכז:
   $$g(x) \equiv \nabla_{\boldsymbol{\theta}} \ln P(x \mid \boldsymbol{\theta}) = f(x) - \langle f \rangle_{\text{model}}$$
   ולפי שיטת הדלתא:
   $$\sigma_{\ln P}(x) = \sqrt{g(x)^\top \, \Sigma_{\boldsymbol{\theta}} \, g(x)}$$
4. **רווח סמך לוג-נורמלי ברמת ביטחון $(1-\alpha)$ עבור $P(x)$** ($z = 1.96$ ל־95%, $z = 2.576$ ל־99%):
   $$P(x) \in \left[\hat{P}(x)\, e^{-z\,\sigma_{\ln P}(x)}, \;\; \hat{P}(x)\, e^{+z\,\sigma_{\ln P}(x)}\right]$$

> **אינטואיציה:** שימו לב ל־$g(x) = f(x) - \langle f \rangle_{\text{model}}$. דפוסים טיפוסיים שקרובים לממוצע הם בעלי $g(x)$ קטן ולכן **רווח סמך צר**; דפוסים נדירים/קיצוניים רחוקים מהממוצע ולכן מקבלים **רווח סמך רחב**.

---

## 7. ראשי פרקים לאימון המודל — קונספטואלית ובפייתון

### הצנרת הקונספטואלית
1. **ייצוג פרמטרים ואנרגיה:** אורזים את $(h_1, \dots, h_N, J_{12}, \dots, J_{N-1,N})$ לוקטור חד-ממדי $\boldsymbol{\theta}$ באורך $K = N + \binom{N}{2}$, ובונים מטריצה משולשית עליונה $B$ כך ש־$E(x) = x^\top B x$.
2. **חישוב יעדים אמפיריים פעם אחת:** מחשבים $\langle x_i \rangle_{\text{data}}$ ו־$\langle x_i x_j \rangle_{\text{data}}$ מתוך מטריצת הדוגמאות $(M \times N)$.
3. **בחירת משטר אימון (מדויק מול MCMC):**
   - $N \le 20$: חישוב $\log Z$ עם `logsumexp` על כל $2^N$ המצבים $\implies$ חישוב NLL מדויק וגרדיאנטים אוטומטיים ב־PyTorch.
   - $N > 20$: הרצת שרשראות גיבס (או מטרופוליס) מקבילות ומתמשכות (persistent) לשערוך $\langle f \rangle_{\text{model}}$, והשמת הגרדיאנט $\nabla_{\boldsymbol{\theta}} \text{NLL} = \langle f \rangle_{\text{model}} - \langle f \rangle_{\text{data}}$ ישירות.
4. **תנאי עצירה ורגולריזציה (L1 אופציונלי):** חישוב רצפת הרעש הברנולית $\hat{\sigma}_k$ ועצירה כשכל $|m_k^{\text{emp}} - m_k^{\text{model}}| \le \alpha \hat{\sigma}_k$.
5. **הערכה ודיאגנוסטיקה:** השוואת שוליים ($y = x$), מרחק KL, חישוב $I_2 / I_N$, והשוואת הסתברויות דפוסים בלוג-לוג עם רווחי סמך (וב־$N > 20$ שימוש ב־AIS לשערוך $Z$).

### ציטוטי קוד ישירים מהתוכנית שלנו (`pairwise_model.py`)

- **חישוב אנרגיה וקטורי $E(x) = x^\top B x$** (`pairwise_model.py`, שורות 146–150):
```python
B = self.build_factors_mat()
energies = torch.einsum('bi,ij,bj->b', samples, B, samples)
```

- **חישוב מדויק של $\log Z$ ו־NLL** (`pairwise_model.py`, שורות 163, 297–305):
```python
log_Z = torch.logsumexp(energies, dim=0)
# בתוך forward():
mean_energies = torch.mean(energies)
log_probs_mean = mean_energies - log_Z
nll = -log_probs_mean
```

- **סריקת גיבס מקבילית (Batched Gibbs)** (`pairwise_model.py`, שורות 608–614):
```python
for neuron_idx in neuron_order:
    i_energy = h[neuron_idx] + sampler_states @ J_sym[:, neuron_idx]
    probs = torch.sigmoid(i_energy)
    sampler_states[:, neuron_idx] = (
        torch.rand(n_chains, device=self.factors.device) < probs).to(self.factors.dtype)
```

- **צעד אימון MCMC, תנאי עצירה לפי std וגרדיאנט ידני** (`pairwise_model.py`, שורות 845–908):
```python
model_marginals = self.get_empirical_marginals(mcmc_samples)
errors = torch.abs(empirical_marginals - model_marginals)
current_stds = torch.sqrt(safe_marginals * (1 - safe_marginals) * (1.0 / n_samples + 1.0 / current_n_samples))
if torch.all(errors <= std_factor * current_stds):
    ... # הגדלת כמות הדגימות או עצירה
ll_gradient = empirical_marginals - model_marginals
gradient = -ll_gradient  # negative log-likelihood gradient
self.factors.grad = gradient
optimizer.step()
```

- **חישוב רב-מידע $I_2, I_N$** (`pairwise_model.py`, שורות 1012–1013):
```python
I_N = S_1 - S_true   # Total correlation information of all orders
I_2 = S_1 - S_2      # Correlation information captured by 2nd-order model
```

- **רווחי סמך באמצעות מטריצת פישר ושיטת הדלתא** (`pairwise_model.py`, שורות 1071, 1095–1096, 1113–1125):
```python
fisher = torch.matmul(F_centered.T, F_centered * probs_all.unsqueeze(1))
noise_scale = (1.0 / m_data) + (1.0 / m_mcmc if m_mcmc is not None else 0.0)
sigma_theta = noise_scale * fisher_inv
quad = torch.sum((g_chunk @ sigma_theta) * g_chunk, dim=1)
ci_low = p_model * torch.exp(-z * sigma_log_p)
ci_high = p_model * torch.exp(z * sigma_log_p)
```

---

## 8. דגימת חשיבות מחושלת — Annealed Importance Sampling (AIS)

### המטרה
לאחר שאימנו מודל גדול ($N > 20$) באמצעות MCMC, יש בידינו את $(\mathbf{h}, \mathbf{J})$ ואפשר לדגום ממנו ממוצעים, אך עדיין אין לנו את $Z$ — ולכן אי אפשר לחשב הסתברות יחידנית $P(x) = e^{E(x)}/Z$ לדפוסים בודדים.

### העיקרון הכללי של AIS (Neal, 2001; Salakhutdinov & Murray, 2008)
נניח שאנו רוצים להעריך את היחס $Z_B / Z_A$ בין התפלגות בסיס פשוטה $p_A(x) = p_A^*(x)/Z_A$ (שקל לדגום ממנה) לבין התפלגות מטרה קשה $p_B(x) = p_B^*(x)/Z_B$ (שממנה ידוע רק המשקל הלא-מנורמל $p_B^*(x)$).

ב**דגימת חשיבות (Importance Sampling)** תמימה, $Z_B / Z_A = \mathbb{E}_{x \sim p_A}\!\big[p_B^*(x)/p_A^*(x)\big]$. בממד גבוה $p_A$ ו־$p_B$ כמעט אינן חופפות, ולכן כמעט כל המשקלים הם $\approx 0$ ומספר קטן של דגימות "מזליסטיות" שולטות בממוצע (שונות ענקית).

**AIS** פותר זאת ע"י בניית סדרה של $K+1$ התפלגויות ביניים $p_0, p_1, \dots, p_K$ שמגשרות בין $p_0 = p_A$ ל־$p_K = p_B$, כאשר $p_k(x) = p_k^*(x)/Z_k$. דרך כללית לבנות את הגשר היא אינטרפולציה גיאומטרית עם $0 = \beta_0 < \beta_1 < \dots < \beta_K = 1$:
$$p_k^*(x) = p_A^*(x)^{1 - \beta_k} \, p_B^*(x)^{\beta_k}$$

עבור כל מסלול בלתי-תלוי $r = 1, \dots, R$:
1. **דגימה והתקדמות לאורך הגשר:**
   - דוגמים $v_1 \sim p_0$ ישירות.
   - עבור $k = 1, \dots, K-1$, דוגמים $v_{k+1}$ בהינתן $v_k$ בעזרת מעבר MCMC $T_k$ (למשל גיבס או מטרופוליס) שמשמר את $p_k$ כהתפלגות אינווריאנטית.
2. **חישוב משקל החשיבות** כמכפלה טלסקופית של יחסים לא-מנורמלים:
   $$w^{(r)} = \frac{p_1^*(v_1)}{p_0^*(v_1)} \cdot \frac{p_2^*(v_2)}{p_1^*(v_2)} \cdots \frac{p_K^*(v_K)}{p_{K-1}^*(v_K)}$$
3. **שערוך היחס:** $\widehat{Z_B / Z_A} = \frac{1}{R}\sum_{r=1}^R w^{(r)}$.

**למה מעדכנים את המשקל *לפני* שמריצים את $T_k$ (ולמה האומד חסר הטיה):** נסתכל על צעד בודד $k-1 \to k$. אם $v_k$ נדגם מתוך $p_{k-1}(x) = p_{k-1}^*(x)/Z_{k-1}$, אז:
$$\mathbb{E}_{v_k \sim p_{k-1}}\!\left[\frac{p_k^*(v_k)}{p_{k-1}^*(v_k)}\right] = \sum_x \frac{p_{k-1}^*(x)}{Z_{k-1}} \cdot \frac{p_k^*(x)}{p_{k-1}^*(x)} = \frac{Z_k}{Z_{k-1}}$$
כל גורם $\frac{p_k^*(v_k)}{p_{k-1}^*(v_k)}$ מודד יחס קטן אחד $\frac{Z_k}{Z_{k-1}}$ — וזה נכון רק כל עוד $v_k$ מתפלג לפי $p_{k-1}$. רק *אחרי* שתיעדנו את המשקל, מריצים את $T_k$ כדי להעביר את $v_{k+1}$ להתפלגות $p_k$ לקראת הצעד הבא. לאורך המסלול השלם $(v_1, \dots, v_K)$ (כאשר כל $T_k$ משמר את $p_k$), התוחלת $\mathbb{E}[w^{(r)}]$ מצטמצמת טלסקופית ל־$\frac{Z_1}{Z_0}\frac{Z_2}{Z_1}\cdots\frac{Z_K}{Z_{K-1}} = \frac{Z_B}{Z_A}$ עבור *כל* $K \ge 1$.

### התמחות למודל הזוגי שלנו
נבחר $p_B^*(x) = e^{E(x)}$ ($Z_B = Z$) ו־$p_A$ בתור ה**מודל הבלתי-תלוי האמיתי** ($J = 0$, $h_i^{\text{ind}} = \ln \frac{\langle x_i \rangle_{\text{data}}}{1 - \langle x_i \rangle_{\text{data}}}$):
$$p_A^*(x) = e^{E_0(x)}, \qquad E_0(x) = \sum_{i=1}^N h_i^{\text{ind}} x_i \implies Z_0 = \prod_{i=1}^N \big(1 + e^{h_i^{\text{ind}}}\big)$$
*(הערה: למה $h_i^{\text{ind}}$ ולא ה־$h_i$ של המודל הזוגי? כי הפעלת $J_{ij}$ משנה את הממוצעים $\langle x_i \rangle$, ולכן $h_i$ של המודל הזוגי מפצה על $J$ ושונה מ־$h_i^{\text{ind}}$. כל $p_A$ ייתן אומד $\hat{Z}$ חסר הטיה, אבל שימוש ב־$h_i^{\text{ind}}$ מבטיח ש־$p_A$ כבר מתאים לקצבי הירי של הדאטה, מה שמגדיל את החפיפה עם $p_B$ ומקטין את השונות של AIS.)*

תחת $p_k^*(x) = e^{E_k(x)}$, האינטרפולציה הגיאומטרית הופכת לאינטרפולציה ליניארית באנרגיות:
$$E_k(x) = (1 - \beta_k)E_0(x) + \beta_k E(x)$$
ומכפלת היחסים הופכת לסכום יציב נומרית ב**מרחב הלוג**:
- דוגמים $v_1 \sim p_0$ (הטלות מטבע בלתי-תלויות עם $p_i = \sigma(h_i^{\text{ind}})$).
- עבור $k = 1, \dots, K$:
  - מוסיפים ל־$\ln w^{(r)}$ את $\ln \frac{p_k^*(v_k)}{p_{k-1}^*(v_k)} = E_k(v_k) - E_{k-1}(v_k) = (\beta_k - \beta_{k-1})\big(E(v_k) - E_0(v_k)\big)$.
  - אם $k < K$, מריצים סריקת גיבס אחת (או יותר) כלפי $p_k$ כדי לקבל את $v_{k+1}$.
- בסוף:
  $$\hat{Z} = Z_0 \cdot \frac{1}{R}\sum_{r=1}^R w^{(r)}, \qquad \hat{P}(x) = \frac{e^{E(x)}}{\hat{Z}}$$

### רמת ביטחון ודיאגנוסטיקה
- **חוסר הטיה:** $\mathbb{E}[\hat{Z}] = Z$ לכל $K \ge 1$.
- **שגיאת התקן של $\ln \hat{Z}$ (ושל כל $\ln \hat{P}(x)$):** מתוך $R$ שרשראות בלתי-תלויות עם ממוצע $\bar{W}$ וסטיית תקן $s_W$:
  $$\text{SE}(\ln \hat{Z}) \approx \frac{s_W}{\bar{W}\sqrt{R}}$$
- **גודל מדגם אפקטיבי של המשקלים:**
  $$\text{ESS}_W = \frac{1}{\sum_r p_r^2} = \frac{(\sum_r W^{(r)})^2}{\sum_r (W^{(r)})^2} = \frac{R}{1 + \text{Var}(W)/\bar{W}^2} \in [1, R]$$
  כאשר $p_r = W^{(r)} / \sum_j W^{(j)}$. באופן שקול, $\text{ESS}_W$ מודד ישירות את השונות היחסית של המשקלים: הוא שווה ל־$R$ כשכל המשקלים שווים ($\text{Var}(W) = 0$), ו־$1$ כששרשרת אחת שולטת. אם $\text{ESS}_W \ll R$, מגדילים את $K$.
- **בדיקת סנדוויץ' דו-כיוונית (Grosse et al., 2015):** AIS קדימה ($P_0 \to P$) נותן חסם תחתון סטוכסטי על $\ln Z$; AIS אחורה ($P \to P_0$, שמתחיל מדגימות גיבס משיווי משקל של $P$) נותן חסם עליון סטוכסטי. כששני החסמים מתלכדים — השערוך של $\hat{Z}$ אמין.

> **דוגמה קצרה:** בהרצת $R = 200$ שרשראות ו־$K = 500$ צעדי $\beta$, אם $\bar{W} = 10.0$ ו־$s_W = 1.4$, אז $\text{SE}(\ln \hat{Z}) \approx \frac{1.4}{10.0\sqrt{200}} \approx 0.01$ — כלומר $\hat{Z}$ (וכל $\hat{P}(x)$) מדויקים עד כדי $\approx \pm 2\%$ ברווח סמך של 95%.
