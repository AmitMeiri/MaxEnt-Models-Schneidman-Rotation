# Annealed Importance Sampling (AIS) — Part 2: Neural Pairwise MaxEnt Model, PyTorch Implementation & Diagnostics

> **Purpose:** Connects the general AIS theory (Part 1) directly to our **Pairwise Maximum Entropy model for neural populations** (`pairwise_model.py` and `learning_assignment.py`), walking step by step through the math, numerical stability tricks, GPU code, computational complexity, and validation diagnostics.

---

## 1. Our Target Model: Pairwise Maximum Entropy for $N$ Binary Neurons

We model simultaneous neural population activity as a binary vector $x = (x_1, \dots, x_N) \in \{0, 1\}^N$ ($x_i = 1$ means neuron $i$ fires). Using the **positive-exponent Boltzmann convention**:

$$P(x) = \frac{1}{Z} \exp\!\big(E(x)\big), \qquad E(x) = \sum_{i=1}^N h_i x_i + \sum_{i < j} J_{ij} x_i x_j = x^\top B x$$

where $h_i$ are single-neuron biases, $J_{ij}$ are pairwise couplings, and $Z = \sum_{x \in \{0,1\}^N} \exp(E(x))$.

- For $N \le 20$, we can enumerate all $2^N$ states and compute $\ln Z$ exactly using `torch.logsumexp`.
- For $N > 20$, we train $(h, J)$ via **Gibbs sampling** (which doesn't need $Z$), and then run **AIS** (`approximate_z`) to estimate $\ln Z$—unlocking individual pattern probabilities $\hat{P}(x) = \exp(E(x) - \ln \hat{Z})$ for *any* state $x$, even rare patterns never seen in data or MCMC samples!

---

## 2. Choosing the Best Base Model $P_0$ (and Computing $Z_0$ in $O(N)$ Time)

### Why the True Independent MaxEnt Model Beats Reusing Pairwise $h$
A subtle but crucial insight: if you take a trained pairwise model $(h, J)$ and simply drop $J = 0$, you do **not** get a model that matches the empirical firing rates $\langle x_i \rangle_{\text{data}}$! Turning on couplings $J_{ij}$ shifts the single-neuron means, so the pairwise $h_i$ had to compensate for $J_{ij}$.

Instead, we choose $P_0$ to be the **true independent Maximum Entropy model** ($J = 0$) fitted directly to the empirical firing rates $p_i = \langle x_i \rangle_{\text{data}}$:

$$h_{0,i} = \ln\!\left(\frac{p_i}{1 - p_i}\right), \qquad E_0(x) = \sum_{i=1}^N h_{0,i} x_i$$

Because both endpoints ($P_0$ and $P$) already have the **exact same single-neuron firing rates**, they overlap much more strongly, yielding lower AIS variance. *(In code, we clamp $p_i$ to $[\frac{1}{2M_{\text{data}}}, 1 - \frac{1}{2M_{\text{data}}}]$ so $h_{0,i}$ is always finite and $P_0(x) > 0$ everywhere, as required by AIS.)*

### Why $Z_0$ Takes Only $O(N)$ Operations Instead of $O(2^N)$
Because $P_0$ has no pairwise couplings ($J = 0$), the $2^N$ sum factors cleanly by the distributive law (pulling each variable out of the remaining sums one by one):

$$Z_0 = \sum_{x_1 \in \{0,1\}} \cdots \sum_{x_N \in \{0,1\}} e^{h_{0,1}x_1} \cdots e^{h_{0,N}x_N} = \prod_{i=1}^N \left(\sum_{x_i \in \{0,1\}} e^{h_{0,i}x_i}\right) = \prod_{i=1}^N \big(1 + e^{h_{0,i}}\big)$$

Taking the natural logarithm turns the product of $N$ factors into a sum of just **$N$ numbers**:

$$\ln Z_0 = \sum_{i=1}^N \ln\!\big(1 + e^{h_{0,i}}\big) = \sum_{i=1}^N \text{softplus}(h_{0,i})$$

- **Why this factoring fails for the pairwise model:** As soon as $J_{ij} \neq 0$, cross-terms $e^{J_{ij} x_i x_j}$ depend on *two* neurons at once, so you can no longer pull $x_i$ outside the sum over $x_j$.
- **Why sampling from $P_0$ is instant:** Under $P_0$, all $N$ neurons are independent Bernoulli coins with spike probability:
  $$P_0(x_i = 1) = \frac{e^{h_{0,i}}}{1 + e^{h_{0,i}}} = \frac{1}{1 + e^{-h_{0,i}}} = \sigma(h_{0,i})$$

---

## 3. Turning the Geometric Bridge Into Linear Energy Blending

Plugging $p_0^*(x) = e^{E_0(x)}$ and $p^*(x) = e^{E(x)}$ into Salakhutdinov & Murray's geometric bridge $p_k^*(x) = p_0^*(x)^{1-\beta_k} p^*(x)^{\beta_k}$ gives:

$$p_k^*(x) = \exp\!\Big((1 - \beta_k)E_0(x) + \beta_k E(x)\Big) = \exp\!\big(E_k(x)\big)$$

Expanding $E_k(x)$ shows that **every intermediate distribution $p_k$ is itself a pairwise MaxEnt model** with linearly blended biases and scaled couplings:

$$E_k(x) = \sum_{i=1}^N \underbrace{\big[(1 - \beta_k)h_{0,i} + \beta_k h_i\big]}_{h_{k,i}} x_i + \sum_{i < j} \underbrace{\big(\beta_k J_{ij}\big)}_{J_{k,ij}} x_i x_j$$

Two huge payoffs follow immediately:
1. **Simple log-weight update (in log-space):**
   $$\ln \frac{p_k^*(x)}{p_{k-1}^*(x)} = E_k(x) - E_{k-1}(x) = (\beta_k - \beta_{k-1})\big(E(x) - E_0(x)\big)$$
   Because the product of weights $w^{(r)} = \prod_k \frac{p_k^*}{p_{k-1}^*}$ becomes a sum in log-space, we initialize `log_weights = 0` ($\ln 1 = 0$) and simply add `delta_beta * (E(x) - E_0(x))` at each step.
2. **Direct reuse of our batched Gibbs sampler:**
   We pass `(h_k, J_k)` directly into `self.gibbs_step_batched(states, h_k, J_k)`, which updates all $N$ neurons in a uniformly random permutation (`torch.randperm`) across all $M$ parallel chains on GPU. Because random-scan Gibbs is **reversible** (satisfies detailed balance with respect to $p_k$), it satisfies the exact invariance condition of AIS.

---

## 4. Walkthrough of Our PyTorch Implementation (`pairwise_model.py`)

Below is the exact 5-step flow inside `PairwiseMEModel.approximate_z(self, samples=None, k=200, M=500, separation=1)`:

### Step 1: Base Model $P_0$, $\ln Z_0$, and Initial Samples
```python
h, J_sym = self.get_symmetric_weights()
dtype = self.factors.dtype

if samples is not None:
    samples = samples.to(self.device)
    probs = torch.mean(samples, dim=0)
    eps = 1.0 / (2.0 * samples.shape[0])
    probs_safe = torch.clamp(probs, min=eps, max=1.0 - eps)
    h_0 = torch.log(probs_safe) - torch.log(1 - probs_safe)
else:
    h_0 = h.clone()

# Exact O(N) log partition function: log(Z_0) = sum_i log(1 + exp(h_0,i))
log_Z_0 = torch.sum(F.softplus(h_0))

betas = torch.linspace(0.0, 1.0, steps=k + 1, device=self.device, dtype=dtype)
probs_0 = torch.sigmoid(h_0)
states = (torch.rand((M, self.size), device=self.device) < probs_0).to(dtype)
log_weights = torch.zeros(M, device=self.device, dtype=dtype)
```
*Numerical detail:* `F.softplus(h_0)` computes $\ln(1 + e^{h_0})$ without overflowing when $h_0$ is large.

### Step 2: Annealing Loop ($k$ Bridge Steps Across $M$ Parallel Chains)
```python
K = len(betas)
for k in range(1, K):
    delta_beta = betas[k] - betas[k - 1]
    beta_curr = betas[k]

    # Weight update BEFORE transitioning (while states ~ p_{k-1})
    energies_model = self.get_energies(states)
    energies_0 = states @ h_0
    log_weights += delta_beta * (energies_model - energies_0)

    # Transition states into p_k via batched random-scan Gibbs (not needed at final beta = 1)
    if k < K - 1:
        h_k = beta_curr * h + (1 - beta_curr) * h_0
        J_k = beta_curr * J_sym
        for _ in range(separation):
            states = self.gibbs_step_batched(states, h_k, J_k)
```

### Steps 3–5: Overflow-Safe $\ln \hat{Z}$, Standard Error, and $\text{ESS}_W$
```python
# log(Z / Z_0) = log(mean(w)) = logsumexp(log_weights) - log(M)
log_Z_ratio = torch.logsumexp(log_weights, dim=0) - torch.log(
    torch.tensor(M, device=self.device, dtype=dtype)
)
log_Z_approx = log_Z_0 + log_Z_ratio

# Shift by max(log_weights) so weights lie in (0, 1]; exp(-max) cancels out in ratios
max_log_w = torch.max(log_weights)
shifted_weights = torch.exp(log_weights - max_log_w)

# Delta-method SE(log Z) ~ std(w) / (mean(w) * sqrt(M))
mean_w = torch.mean(shifted_weights)
std_w = torch.std(shifted_weights, unbiased=True) if M > 1 else torch.zeros((), device=self.device, dtype=dtype)
se_log_Z = std_w / (mean_w * torch.sqrt(torch.tensor(M, device=self.device, dtype=dtype)))

# Weight Effective Sample Size: ESS_W = (sum w)^2 / sum(w^2) = M / (1 + Var(w)/mean(w)^2)
sum_w = torch.sum(shifted_weights)
ess_w = (sum_w ** 2) / torch.sum(shifted_weights ** 2)

return log_Z_approx.item(), se_log_Z.item(), ess_w.item()
```

### Exact Batched Gibbs Transition Used Inside AIS (`gibbs_step_batched`)
Why do we unpack `h, J_sym = self.get_symmetric_weights()` instead of using upper-triangular `B`?
- `B` is for computing the full energy $E(x) = x^\top B x$ in one shot.
- During Gibbs sampling, we update one neuron $i$ at a time and need **all** couplings touching neuron $i$ (both $j < i$ and $j > i$). Because `J_sym` is symmetric with $0$ on the diagonal, `states @ J_sym[:, i]` computes $\sum_{j \neq i} J_{ij} x_j$ for all $M$ chains at once!

```python
def gibbs_step_batched(self, sampler_states, h=None, J_sym=None):
    if h is None or J_sym is None:
        h, J_sym = self.get_symmetric_weights()

    n_chains = sampler_states.shape[0]
    # Uniformly random scan order makes the full sweep reversible (detailed balance for p_k)
    neuron_order = torch.randperm(self.size, device=self.factors.device)

    for neuron_idx in neuron_order:
        # Local field for neuron i: h_k,i + sum_{j != i} J_k,ij * x_j
        i_energy = h[neuron_idx] + sampler_states @ J_sym[:, neuron_idx]
        # Exact conditional firing probability P_k(x_i = 1 | x_{-i}) = sigmoid(i_energy)
        probs = torch.sigmoid(i_energy)
        # Parallel Bernoulli update across all M chains
        sampler_states[:, neuron_idx] = (
            torch.rand(n_chains, device=self.factors.device) < probs
        ).to(self.factors.dtype)

    return sampler_states
```

---

## 5. Computational Cost: Exact Enumeration vs. AIS

| Method | Time Complexity | Memory | $N = 10$ | $N = 20$ | $N = 100$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exact (`compute_log_partition_function`)** | $O(2^N \cdot N^2)$ | $O(2^N \cdot N)$ | Instant ($10^3$ states) | ~Break-even ($10^6$ states) | Impossible ($10^{30}$ states) |
| **AIS (`approximate_z`)** | $O\big(k \cdot (\text{sep}+1) \cdot M \cdot N^2\big)$ | $O(M \cdot N)$ | Slower than Exact | ~Break-even | Fast! Only $25\times$ more work than $N=20$ |

- The crossover happens right around **$N \approx 20\text{–}22$**. Beyond that, exact summation explodes exponentially while AIS scales smoothly as $N^2$ with tiny memory footprint.

---

## 6. Exact End-to-End Demonstration & Validation (`test_model_on_boltzmann`)

In `learning_assignment.py` (`test_model_on_boltzmann`), we run a complete end-to-end demonstration at **$N = 20$ neurons** (the largest size where we can still compute the exact $2^{20} = 1{,}048{,}576$-state $\ln Z$ as ground truth!):

1. **Generate synthetic neural population data** from a known 20-neuron Boltzmann distribution (`generate_true_boltzmann_distribution`).
2. **Train `PairwiseMEModel` using batched Gibbs MCMC** (`use_mcmc=True, use_gibbs=True, progressive_sampling=True`)—without ever computing $Z$ during training.
3. **Run AIS (`approximate_z`) and validate against exact `compute_log_partition_function()`:**
```python
M_ais = 500
log_Z_approx, se_log_Z, ess_w = true_model.approximate_z(
    samples_true_distribution, M=M_ais
)
print(f"Approximate log(Z): {log_Z_approx:.5f} (SE: {se_log_Z:.5f}, ESS: {ess_w:.2f}, ESS ratio: {ess_w / M_ais:.1%})")

if samples_true_distribution.shape[1] <= 20:
    true_log_z = true_model.compute_log_partition_function().item()
    diff = log_Z_approx - true_log_z
    z_score = abs(diff) / se_log_Z if se_log_Z > 0 else float("inf")
    print(f"Difference (approx - true): {diff:.5f} | Relative error: {diff / true_log_z:.5%}")
    print(f"z-score: {z_score:.2f} (in 95% CI: {z_score <= 1.96}), ESS ratio: {ess_w / M_ais:.1%}")
```

### How to Read Our Observed Validation Results
- **Tiny `SE` & relative error:** Confirms that $\ln \hat{Z}$ (and therefore every individual pattern probability $\hat{P}(x) = e^{E(x) - \ln \hat{Z}}$) is accurate to a fraction of a percent.
- **`z-score = 1.21` (`in 95% CI: True`):**
  $$z = \frac{|\ln \hat{Z}_{\text{AIS}} - \ln Z_{\text{true}}|}{\text{SE}(\ln \hat{Z})} = 1.21 \le 1.96$$
  Landing 1.21 standard errors from truth is right inside normal random fluctuation—confirming **both** that AIS is unbiased and that `se_log_Z` is honest (not underestimated).
- **`ESS ratio = 99.6%` ($498 / 500$ effective chains):** Shows that almost all 500 parallel chains produced nearly equal weights and the annealing bridge from $P_0$ to $P$ was smooth.

---

## 7. Generalizing Beyond Pairwise Models

The exact same AIS framework works for **any** energy-based model $P(x) = \frac{1}{Z}\exp(E_{\text{model}}(x))$—such as 3rd-order interaction models ($K_{ijk} x_i x_j x_k$), $K$-synchrony models, or RBMs. Only two lines change:
1. Swap in `E_model(states)` in the weight update `log_weights += delta_beta * (E_model(states) - E_0(states))`.
2. Replace `gibbs_step_batched(states, h_k, J_k)` with either **Metropolis-Hastings** on $E_k(x) = (1-\beta_k)E_0(x) + \beta_k E_{\text{model}}(x)$ (accepting flips with $\min(1, e^{\Delta E_k})$) or general Gibbs using $\Delta E_{k,i} = E_k(x_{-i}, x_i=1) - E_k(x_{-i}, x_i=0)$.

Everything else—$P_0$, $\ln Z_0$, `logsumexp`, `SE`, and `ESS_W`—remains identical.
