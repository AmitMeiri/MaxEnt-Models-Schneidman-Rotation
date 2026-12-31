# Annealed Importance Sampling (AIS) — Part 1: General Theory and Salakhutdinov & Murray (2008)

> **Purpose:** A clear, self-contained walkthrough of Annealed Importance Sampling (AIS) designed for visual explanation and study, grounded in Radford Neal (2001) and Ruslan Salakhutdinov & Iain Murray (2008), *"On the Quantitative Analysis of Deep Belief Networks"* (ICML 2008, `doi:10.1145/1390156.1390266`).

---

## 1. The Core Problem: The Intractable Partition Function $Z$

In energy-based probabilistic models—such as Ising models, Maximum Entropy models for neural populations, and Restricted Boltzmann Machines (RBMs)—the probability of a state $v$ is defined through an unnormalized weight $p^*(v)$ divided by a normalizing constant $Z$ (the **partition function**):

$$p(v) = \frac{p^*(v)}{Z}, \qquad Z = \sum_{v} p^*(v)$$

- Computing the unnormalized score $p^*(v)$ for a single state $v$ is fast.
- Computing $Z$ requires summing over **all** possible states. For $N$ binary variables, there are $2^N$ states:
  - At $N = 10$: $2^{10} = 1{,}024$ (instant).
  - At $N = 20$: $2^{20} \approx 10^6$ (manageable).
  - At $N = 40$: $2^{40} \approx 10^{12}$ (impossible to sum directly).

### Why Standard MCMC Is Not Enough
Markov Chain Monte Carlo (MCMC) methods—like Metropolis-Hastings and Gibbs sampling—can draw samples $v^{(1)}, \dots, v^{(M)} \sim p(v)$ **without knowing $Z$**, because acceptance ratios $\frac{p^*(v')}{p^*(v)}$ cancel $Z$ out.

That lets us estimate **averages (expectations)** like firing rates and pairwise correlations. However, once a model is trained with MCMC, we still cannot answer basic questions that require $Z$:
1. What is the exact probability $p(v)$ of a specific (potentially rare) test pattern $v$?
2. What is the model's log-likelihood $\frac{1}{M}\sum_m \ln p(v^{(m)})$ on held-out test data?
3. How do two different models compare quantitatively?

This was the exact bottleneck tackled by **Salakhutdinov & Murray (2008)** when evaluating Deep Belief Networks and Boltzmann Machines.

---

## 2. Why Naive Importance Sampling Fails

Suppose we have:
- A **tractable base distribution** $p_A(v) = \frac{p_A^*(v)}{Z_A}$ that we can sample from directly and whose normalizing constant $Z_A$ is known analytically.
- Our **intractable target distribution** $p_B(v) = \frac{p_B^*(v)}{Z_B}$, where we know $p_B^*(v)$ but not $Z_B$.

A classic one-line trick called **Importance Sampling** rewrites the ratio $\frac{Z_B}{Z_A}$ as an expectation under $p_A$:

$$\frac{Z_B}{Z_A} = \frac{1}{Z_A}\sum_v p_B^*(v) = \sum_v \underbrace{\frac{p_A^*(v)}{Z_A}}_{p_A(v)} \cdot \frac{p_B^*(v)}{p_A^*(v)} = \mathbb{E}_{v \sim p_A}\!\left[\frac{p_B^*(v)}{p_A^*(v)}\right]$$

In principle, we could draw $M$ samples $v^{(1)}, \dots, v^{(M)} \sim p_A$ and average the importance weights $w^{(r)} = \frac{p_B^*(v^{(r)})}{p_A^*(v^{(r)})}$.

**Why this breaks in high dimensions:**
In a space of $2^N$ states, $p_A$ and $p_B$ live in completely different pockets of probability mass—they barely overlap. Almost every sample drawn from $p_A$ lands where $p_B^*(v) \approx 0$ (weight $\approx 0$), while a vanishingly rare sample lands where $p_B^*(v)$ is huge (enormous weight). The average is dominated by 1 lucky draw out of millions, giving **catastrophic variance** and severely underestimating $Z_B$.

---

## 3. The Big Idea of AIS: Building a Bridge of Stepping Stones

Instead of jumping across a wide chasm from $p_A$ to $p_B$ in one leap, **Annealed Importance Sampling (AIS)** (Neal, 2001; Salakhutdinov & Murray, 2008) builds a smooth **bridge of $K+1$ intermediate distributions**:

$$p_0, \; p_1, \; p_2, \; \dots, \; p_K \qquad \text{with } p_0 = p_A \text{ and } p_K = p_B$$

Each intermediate distribution has the form $p_k(v) = \frac{p_k^*(v)}{Z_k}$, where consecutive distributions $p_{k-1}$ and $p_k$ are very close to each other and **overlap heavily**.

### The Big Idea in the Name: Why *Annealed* *Importance* *Sampling*?
- **Sampling:** drawing random states via Monte Carlo.
- **Annealed:** slowly morphing ("cooling") from an easy base distribution $p_0$ to the hard target $p_K$ through intermediate steps $\beta_0 \to \dots \to \beta_K$ (inspired by simulated annealing).
- **Importance:** reweighting each trajectory by its **importance weight** $w^{(r)} = \prod_k \frac{p_k^*(v_k)}{p_{k-1}^*(v_k)}$ to correct for the fact that we sampled from an easier proposal process rather than directly from $p_K$—telling us how "important" (under- or over-represented) each sample is under the target distribution. That reweighting is what turns heuristic simulated annealing into an **exact, unbiased** estimator.

### Geometric Interpolation (Equation 10 of Salakhutdinov & Murray, 2008)
A general way to define the bridge is to choose an annealing schedule $0 = \beta_0 < \beta_1 < \dots < \beta_K = 1$ and set:

$$p_k^*(v) = p_A^*(v)^{1 - \beta_k} \, p_B^*(v)^{\beta_k}$$

- At $\beta_0 = 0$: $p_0^*(v) = p_A^*(v)$ (the easy base model).
- At $\beta_K = 1$: $p_K^*(v) = p_B^*(v)$ (our exact target model).
- Between $0$ and $1$: the distribution smoothly morphs from $p_A$ into $p_B$.

### The Telescoping Product
The unknown ratio $\frac{Z_B}{Z_A}$ now splits into a telescoping product of $K$ **tiny, easy-to-estimate ratios**:

$$\frac{Z_B}{Z_A} = \frac{Z_1}{Z_0} \cdot \frac{Z_2}{Z_1} \cdot \frac{Z_3}{Z_2} \cdots \frac{Z_K}{Z_{K-1}}$$

---

## 4. The AIS Algorithm (Step by Step)

To estimate $\frac{Z_B}{Z_A}$, we run **$M$ independent parallel chains** (trajectories). For each chain $r = 1, \dots, M$:

1. **Start at the easy end:** Sample $v_1 \sim p_0$ directly (no MCMC needed).
2. **Walk across the bridge ($k = 1, \dots, K$):**
   - For $k = 1, \dots, K-1$, generate $v_{k+1}$ from $v_k$ using an MCMC transition kernel $T_k(v' \mid v)$ (such as Gibbs sampling or Metropolis-Hastings) whose invariant distribution is $p_k$.
   - *(Notice: at $k = K$, no final transition $T_K$ is needed.)*
3. **Compute the importance weight for chain $r$:**
   $$w^{(r)} = \frac{p_1^*(v_1)}{p_0^*(v_1)} \cdot \frac{p_2^*(v_2)}{p_1^*(v_2)} \cdots \frac{p_{K-1}^*(v_{K-1})}{p_{K-2}^*(v_{K-1})} \cdot \frac{p_K^*(v_K)}{p_{K-1}^*(v_K)}$$
4. **Average across all $M$ independent chains:**
   $$\widehat{\left(\frac{Z_B}{Z_A}\right)} = \frac{1}{M} \sum_{r=1}^M w^{(r)}, \qquad \hat{Z}_B = Z_A \cdot \frac{1}{M} \sum_{r=1}^M w^{(r)}$$

---

## 5. Why It Works: Intuition Behind the Weight Order & Unbiasedness

### Why Update the Weight *Before* Running $T_k$?
Look at a single tiny step $k-1 \to k$. Suppose $v_k$ is distributed according to $p_{k-1}(v) = \frac{p_{k-1}^*(v)}{Z_{k-1}}$. What is the expected value of the ratio $\frac{p_k^*(v_k)}{p_{k-1}^*(v_k)}$?

$$\mathbb{E}_{v_k \sim p_{k-1}}\!\left[\frac{p_k^*(v_k)}{p_{k-1}^*(v_k)}\right] = \sum_v \frac{p_{k-1}^*(v)}{Z_{k-1}} \cdot \frac{p_k^*(v)}{p_{k-1}^*(v)} = \frac{1}{Z_{k-1}} \sum_v p_k^*(v) = \frac{Z_k}{Z_{k-1}}$$

Each factor $\frac{p_k^*(v_k)}{p_{k-1}^*(v_k)}$ measures one tiny stepping-stone ratio $\frac{Z_k}{Z_{k-1}}$—and that exact cancellation only works while $v_k$ is still distributed like $p_{k-1}$! Only **after** recording that factor do we apply $T_k$ to nudge the sample forward into $p_k$ for the next step.

### Why AIS Is Strictly Unbiased (Even Without Full Equilibration!)
Unlike simulated annealing (which is heuristic and biased if cooled too fast), AIS is **mathematically unbiased** ($\mathbb{E}[w^{(r)}] = \frac{Z_B}{Z_A}$) for **any** number of steps $K \ge 1$ and **any** number of MCMC sweeps per step!

Here is the key idea from Neal (2001) and Salakhutdinov & Murray (2008):
- View the entire trajectory $(v_1, v_2, \dots, v_K)$ as a single point in an extended state space.
- Define a forward proposal distribution $q(v_1, \dots, v_K) = p_0(v_1) \prod_{k=1}^{K-1} T_k(v_{k+1} \mid v_k)$ and a reverse target distribution $\tilde{p}(v_1, \dots, v_K) = p_K(v_K) \prod_{k=1}^{K-1} \tilde{T}_k(v_k \mid v_{k+1})$, where $\tilde{T}_k$ is the reverse kernel of $T_k$ (for a reversible kernel like Metropolis-Hastings or random-scan Gibbs, $\tilde{T}_k = T_k$).
- Because each $T_k$ leaves $p_k$ invariant (detailed balance: $p_k(v_k) T_k(v_{k+1} \mid v_k) = p_k(v_{k+1}) \tilde{T}_k(v_k \mid v_{k+1})$), the ratio of the unnormalized extended target to the forward proposal simplifies **identically** to $w^{(r)} \cdot Z_A$!
- Therefore, the importance weight $w^{(r)}$ automatically corrects for any lag between $p_{k-1}$ and $p_k$. Adding more steps $K$ or more MCMC sweeps simply **reduces the variance** of $w^{(r)}$.

---

## 6. Measuring Confidence: Standard Error, $\text{ESS}_W$, and Bidirectional Bounds

Because the $M$ AIS chains are strictly independent, we can quantify uncertainty directly:

1. **Standard Error of $\ln \hat{Z}_B$ (Delta Method):**
   Let $\bar{w}$ and $s_w$ be the sample mean and sample standard deviation of the $M$ weights $w^{(1)}, \dots, w^{(M)}$. Since $\text{SE}(\bar{w}) = \frac{s_w}{\sqrt{M}}$, the Delta Method for $\ln \bar{w}$ gives:
   $$\text{SE}(\ln \hat{Z}_B) \approx \frac{s_w}{\bar{w}\sqrt{M}}$$
   A **95% confidence interval** for $\ln Z_B$ is $\ln \hat{Z}_B \pm 1.96 \, \text{SE}(\ln \hat{Z}_B)$, which translates in probability space to $\hat{p}(v) \cdot \exp\!\big(\pm 1.96\,\text{SE}(\ln \hat{Z}_B)\big)$.

2. **Weight Effective Sample Size ($\text{ESS}_W$):**
   Normalize the weights so they sum to $1$: $p_r = \frac{w^{(r)}}{\sum_{j=1}^M w^{(j)}}$. Comparing the variance of a weighted average ($\propto \sum_r p_r^2$) to an unweighted average ($\propto 1/M_{\text{eff}}$) yields:
   $$\text{ESS}_W = \frac{1}{\sum_{r=1}^M p_r^2} = \frac{\left(\sum_{r=1}^M w^{(r)}\right)^2}{\sum_{r=1}^M \left(w^{(r)}\right)^2} = \frac{M}{1 + \text{Var}(w)/\bar{w}^2} \in [1, M]$$
   - $\text{ESS}_W = M$: all weights are equal (ideal, zero weight variance).
   - $\text{ESS}_W = 1$: one chain dominates (bridge is too coarse; increase $K$).

3. **Catching Silent Failures — Bidirectional AIS (Grosse et al., 2015):**
   Even though $\mathbb{E}[\hat{Z}] = Z$ is unbiased, Jensen's inequality implies $\mathbb{E}[\ln \hat{Z}] \le \ln Z$—so Forward AIS ($p_A \to p_B$) tends to give a **stochastic lower bound** on $\ln Z$ if chains miss a mode. Running **Reverse AIS** ($p_B \to p_A$, starting from equilibrated samples of $p_B$) estimates $Z_A / Z_B$, giving a **stochastic upper bound** on $\ln Z$. When Forward and Reverse bounds overlap, convergence is confirmed.
