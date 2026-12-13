<div align="center">

# 🎰 Multi-Armed Bandits: Regret Minimisation, Poisson Doors & Fast KL-UCB

**CS 747 · Foundations of Intelligent and Learning Agents · IIT Bombay (Autumn 2025)**
**Programming Project 1**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Topic](https://img.shields.io/badge/topic-Reinforcement%20Learning-8A2BE2)](#)
[![Assignment](https://img.shields.io/badge/📄_Problem_statement-cse.iitb.ac.in-blue)](https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-1/programming-assignment-1.html)
[![Report](https://img.shields.io/badge/📑_Report-PDF-red)](report/report.pdf)

<img src="assets/thompson_posteriors.gif" width="640" alt="Thompson Sampling posteriors sharpening around the best arm"/>

*Thompson Sampling in action: the Beta posterior over each arm's mean sharpens as it is pulled, and almost all pulls go to the best arm.*

</div>

---

## 📚 Contents

- [Overview](#-overview)
- [Task 1: UCB, KL-UCB and Thompson Sampling](#-task-1--ucb-kl-ucb-and-thompson-sampling)
- [Task 2: The Poisson Doors](#-task-2--the-poisson-doors)
- [Task 3: Optimised KL-UCB (≈9–30× faster)](#-task-3--optimised-kl-ucb)
- [Bonus: Batching That Gives Identical Trajectories](#-bonus--batching-that-gives-identical-trajectories)
- [Key Takeaways](#-key-takeaways)
- [Repository Structure & Running](#-repository-structure--running)
- [References](#-references)

---

## 🧭 Overview

A **multi-armed bandit** is the simplest setting for the *exploration vs. exploitation* trade-off. An agent repeatedly picks one of $K$ arms, each with an unknown reward distribution, and wants to keep its **regret** small. Regret is the reward lost by not always pulling the best arm:

$$
R_T \;=\; T\,p^\star \;-\; \mathbb{E}\Big[\sum_{t=1}^{T} r_t\Big]
$$

The assignment ([official problem statement](https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-1/programming-assignment-1.html)) has three parts:

| Task | Problem | What I built |
|:---:|---|---|
| **1** | Bernoulli bandits: implement the classic regret-optimal algorithms | UCB, KL-UCB (binary-search solver), Thompson Sampling |
| **2** | *Poisson Doors*: break through any door in as few strikes as possible | A **James–Stein / Clevenson–Zidek shrinkage** estimator with a greedy "fewest expected strikes" rule |
| **3** | Make KL-UCB much faster *without* hurting regret | **Warm-started Newton–Raphson** plus **exponential + binary search for batched pulls** |
| Bonus | Batching that reproduces the *exact* KL-UCB trajectory | A **worst-case-safe** batch size |

---

## 🎯 Task 1: UCB, KL-UCB and Thompson Sampling

Each algorithm uses the same `give_pull()` / `get_reward()` interface ([`src/task1.py`](src/task1.py)).

<details>
<summary><b>🔍 Click to expand: the three index rules</b></summary>

<br/>

**UCB.** Pull every arm once (round-robin), then pick

$$
\text{ucb}_a^t = \hat p_a^t + \sqrt{\frac{2\ln t}{u_a^t}}
$$

**KL-UCB.** Pick the arm with the largest $q$ satisfying

$$
u_a^t \, \mathrm{KL}(\hat p_a^t, q) \le \ln t + c \ln\ln t
$$

The root $q$ is found by **binary search** (at most 100 iterations, tolerance $10^{-4}$), with **$c = 1$**, which gave the best regret in my experiments.

**Thompson Sampling.** Keep a $\mathrm{Beta}(s_a+1,\, f_a+1)$ posterior for every arm, draw one sample from each, and pull the arm with the largest sample:

```python
samples = np.random.beta(successes + 1, failures + 1)
arm = np.argmax(samples)
```

</details>

### 📈 Results: regret vs. horizon (horizons up to ≈ 262k)

<table>
<tr>
<td align="center"><img src="assets/report/regret_eps_greedy.png" width="360"/><br/><b>ε-Greedy</b>: linear, ≈ 12,500</td>
<td align="center"><img src="assets/report/regret_ucb.png" width="360"/><br/><b>UCB</b>: logarithmic, ≈ 1,500</td>
</tr>
<tr>
<td align="center"><img src="assets/report/regret_kl_ucb.png" width="360"/><br/><b>KL-UCB</b>: logarithmic, ≈ 190</td>
<td align="center"><img src="assets/report/regret_thompson.png" width="360"/><br/><b>Thompson Sampling</b>: logarithmic, ≈ 110 🏆</td>
</tr>
</table>

> **💡 Insight.** ε-greedy never stops exploring at random, so its regret grows **linearly**. All three principled methods grow **logarithmically**, but with very different constants. Thompson Sampling ≈ 110 < KL-UCB ≈ 190 ≪ UCB ≈ 1,500. KL-UCB's confidence bound uses the KL divergence of the Bernoulli distribution, so it is much tighter than UCB's Hoeffding bound, and Thompson Sampling's posterior sampling is the most efficient of the three in practice.

---

## 🚪 Task 2: The Poisson Doors

<div align="center">
<img src="assets/door_game.gif" width="560" alt="Poisson doors game from the assignment page"/><br/>
<sub>The interactive door simulator from the <a href="https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-1/programming-assignment-1.html">assignment page</a></sub>
</div>

### The problem

> You are in a room with several doors and must break through **any one** of them. Every door starts with strength $H_0 = 100$. On each step you strike one door, and its strength drops by a random amount $\alpha \sim \text{Poisson}(\mu_i)$, where each door has its own unknown mean $\mu_i \in (0, 3)$. The game ends as soon as any door's strength falls below 0. There are at most 30 doors.
>
> **Goal:** minimise the expected number of strikes.

This is **not** a standard bandit problem. Damage you deal to a door stays with it, so exploring is costly in a way a regret bonus does not capture. Once you have weakened a door, sticking with it is often better even if it isn't the strongest. The whole game therefore depends on **estimating the $\mu_i$ well from very little data**.

### My approach: shrinkage estimation and a greedy commitment

1. Strike every door once.
2. Estimate every door's mean by **shrinking** its empirical mean $\bar\Lambda_i$ toward the global average damage. This follows Stein's paradox and the Clevenson–Zidek estimator for Poisson means:

$$
\mu_{\text{global}}^t = \frac{\sum_i (H_0 - H_i^t)}{\sum_i n_i^t},
\qquad
P = \frac{\gamma + K - 1}{\sum_i \bar\Lambda_i^t + \gamma + K - 1}
$$

$$
\hat\lambda_i^t = \mu_{\text{global}}^t + (1 - P)\,\big(\bar\Lambda_i^t - \mu_{\text{global}}^t\big)
$$

3. Strike the door with the **fewest expected remaining strikes**:

$$
i_t^\star = \arg\min_i \frac{H_i^t}{\hat\lambda_i^t}
$$

<details>
<summary><b>🤔 Why shrink toward the global mean instead of toward zero?</b></summary>

<br/>

The original Clevenson–Zidek estimator shrinks Poisson means toward **0**. That is too pessimistic here: we already know the doors are taking damage. Shrinking toward the **pooled average damage** (following Albert 1981 and Efron & Morris 1973) keeps the estimates on the right scale and still reduces their variance. That matters most early on, when each door has only been struck a handful of times. I used $\gamma = K-1$, which corresponds to $c = b = 2(K-1)$ in the Clevenson–Zidek parametrisation.

</details>

<div align="center">
<img src="assets/poisson_doors_policy.gif" width="640" alt="Shrinkage policy striking doors"/><br/>
<sub><b>The policy in one simulated run</b> (rendered from the Task 2 policy in this repo). After one exploratory strike per door, it commits. In this run, door 4 (μ = 2.6) happened to deal low damage on its first strike, so the policy committed to door 2 (μ = 2.3). Once a door is weakened, staying with it is the better bet: this is the sunk-cost trade-off described above.</sub>
</div>

---

## ⚡ Task 3: Optimised KL-UCB

Standard KL-UCB solves a non-linear equation for **every arm at every time step**. That is accurate but slow. My optimised version ([`src/task3.py`](src/task3.py)) uses two ideas.

### 1. Newton–Raphson with warm starts

The binary-search solver is replaced by Newton's method:

$$
q_{n+1} = q_n - \frac{\mathrm{KL}(\hat p_i, q_n) - \dfrac{\ln t + c\ln\ln t}{u_i^t}}{\dfrac{\partial}{\partial q}\mathrm{KL}(\hat p_i, q_n)}
$$

- The numerator $\ln t + c \ln\ln t$ is shared by all arms, so it is **computed once per step**.
- Each arm's previous root is **cached and reused as the starting point**. Consecutive roots barely move, so Newton converges in a few iterations. Binary search can't reuse the previous answer this way, because the new root may lie outside the old bracket.

### 2. Batched pulls by exponential + binary search

We never need the exact KL-UCB values, only **which arm has the largest one**. If the current best arm $i^\star$ will stay best for the next $s$ pulls, we can pull it $s$ times without recomputing anything.

```mermaid
flowchart LR
    A[Compute KL-UCB for all arms] --> B[Current best arm i*]
    B --> C{"Is batch s' safe?<br/>after s' more pulls, does i*<br/>still have the top KL-UCB?"}
    C -- yes --> D["s' ← 2s'<br/>(exponential search)"] --> C
    C -- no --> E["Binary search in (s'/2, s']"]
    E --> F[Pull i* s times without recomputing]
    F --> A
```

- No batching during the first $\lfloor T/10\rfloor$ pulls, while the empirical means are still unreliable.
- Searching for the "first unsafe batch" in a monotone 1…1 0…0 sequence takes $O(\log s)$ safety checks.
- I used **$c = 1.5$** for this variant.

### 📊 Results

<div align="center">
<img src="assets/report/kl_ucb_standard_vs_optimized.png" width="900" alt="Standard vs optimised KL-UCB: regret and runtime"/>
</div>

| Horizon | Standard KL-UCB time | Optimised time | **Speed-up** |
|:---:|:---:|:---:|:---:|
| ~1,000 | ≈ 0.34 s | ≈ 0.04 s | **≈ 9×** |
| ~16,000 | ≈ 5.8 s | ≈ 0.19 s | **≈ 30×** |

> **💡 Insight.** The speed-up **grows with the horizon**. Later in a run the empirical means stabilise, so the safe batches get longer and longer, and most steps skip KL-UCB computation entirely. Regret did not get worse: it was slightly *lower* than the baseline, partly because this variant uses a smaller exploration constant ($c = 1.5$).

---

## 🎁 Bonus: Batching That Gives Identical Trajectories

The Task 3 batching assumes the best arm's empirical mean won't change much during a batch. To reproduce the **exact** trajectory of standard KL-UCB, a batch has to be safe even in the **worst case**, where the best arm returns 0 on every pull in the batch:

$$
\hat p_{i^\star}^{\,\text{worst}} = \frac{\hat p_{i^\star}\, u_{i^\star}^t}{u_{i^\star}^t + s'}
$$

$$
\mathrm{KL\text{-}UCB}\big(\hat p_{i^\star}^{\,\text{worst}},\, u_{i^\star}^t + s',\, t+s'\big) \;>\; \mathrm{KL\text{-}UCB}\big(\hat p_j,\, u_j^t,\, t+s'\big) \quad \forall j \ne i^\star
$$

The same exponential + binary search then finds the largest batch size that is guaranteed to be safe.

<div align="center">
<img src="assets/report/worst_case_batching_trajectories.png" width="900" alt="Worst-case batching reproduces standard trajectories"/><br/>
<sub>Bottom-left: the absolute difference between standard and worst-case-batched cumulative regret is <b>zero</b> for all three seeds (the panel is empty). Bottom-right: the two trajectories lie exactly on top of each other.</sub>
</div>

---

## 🧠 Key Takeaways

- **Tight confidence bounds matter.** Moving from Hoeffding bounds (UCB) to KL bounds (KL-UCB) cut regret by about 8× on the same instances.
- **Bayesian sampling works very well in practice.** Thompson Sampling had the lowest regret of all the methods.
- **When exploring is expensive, estimate better rather than explore more.** Shrinkage estimators borrow strength across arms and make decisions from little data reliable.
- **Ask only the question you need answered.** KL-UCB only needs the *arg-max*, not the exact index values, and that observation gives up to a 30× speed-up.

---

## 🗂 Repository Structure & Running

```
Multi-Armed-Bandits/
├── src/
│   ├── task1.py      # ε-greedy (given), UCB, KL-UCB, Thompson Sampling
│   ├── task2.py      # Poisson Doors env + shrinkage StudentPolicy
│   └── task3.py      # KL_UCB_Optimized (Newton + batching), KL_UCB_Bonus (worst-case batching)
├── report/report.pdf
├── assets/           # GIFs and plots used in this README
├── references.txt
└── requirements.txt
```

<details>
<summary><b>▶️ How to run</b></summary>

<br/>

These files plug into the course's starter framework (`simulator.py`, `autograder.py`, `bernoulli_bandit.py`, `door_game.py`), which can be downloaded from the [assignment page](https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-1/programming-assignment-1.html). Copy the files from `src/` into the starter directory, then:

```bash
pip install -r requirements.txt

python autograder.py --task 1 --algo all   # UCB, KL-UCB, Thompson
python autograder.py --task 2              # Poisson Doors
python autograder.py --task 3              # Optimised KL-UCB
python simulator.py                        # regret plots (Tasks 1 & 3)
python door_game.py                        # interactive door game (needs pygame)
```

</details>

---

## 📖 References

1. [Problem statement: CS 747 Programming Project 1 (IIT Bombay, Autumn 2025)](https://www.cse.iitb.ac.in/~shivaram/teaching/old/cs747-a2025/pa-1/programming-assignment-1.html)
2. J. H. Albert, *Simultaneous estimation of Poisson means*, Journal of Multivariate Analysis 11(3), 1981. [doi:10.1016/0047-259X(81)90084-1](https://doi.org/10.1016/0047-259X(81)90084-1)
3. B. Efron & C. Morris, *Stein's Estimation Rule and Its Competitors: An Empirical Bayes Approach*, JASA 68(341), 1973. [JSTOR](http://www.jstor.org/stable/2284155)
4. [Poisson distribution (Wikipedia)](https://en.wikipedia.org/wiki/Poisson_distribution) · [Newton's method (Wikipedia)](https://en.wikipedia.org/wiki/Newton%27s_method)

<div align="center"><sub>Course instructor: Prof. Shivaram Kalyanakrishnan · Assignment prepared by the CS 747 TAs · Implementation & report by Gokul R</sub></div>
