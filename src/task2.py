import numpy as np
from typing import List, Optional, Dict, Tuple

# =========================================================
# ===============   ENVIRONMENT (Poisson)   ===============
# =========================================================

class PoissonDoorsEnv:
    """
    This creates a Poisson environment. There are K doors and each has an associated mean.
    In each step you pick an arm i. Damage to a door is drawn from its corresponding
    Poisson Distribution. Initial health of each door is H0 and decreases by damage in each step.
    Game ends when any door's health < 0.
    """
    def __init__(self, mus: List[float], H0: int = 100, rng: Optional[np.random.Generator] = None):
        self.mus = np.array(mus, dtype=float)
        assert np.all(self.mus > 0), "Poisson means must be > 0"
        self.K = len(mus)
        self.H0 = H0
        self.rng = rng if rng is not None else np.random.default_rng()
        self.reset()

    def reset(self):
        self.health = np.full(self.K, self.H0, dtype=float)
        self.t = 0
        return self.health.copy()

    def step(self, arm: int) -> Tuple[float, bool, Dict]:
        reward = float(self.rng.poisson(self.mus[arm]))
        self.health[arm] -= reward
        self.t += 1
        done = np.any(self.health < 0.0)
        return reward, done, {"reward": reward, "health": self.health.copy(), "t": self.t}


# =========================================================
# =====================   POLICIES   ======================
# =========================================================

class Policy:
    """
    Base Policy interface.
    - Implement select_arm(self, t) to return an int in [0, K-1] to choose an arm.
    - Optionally override update(...) for custom learning.
    """
    def __init__(self, K: int, rng: Optional[np.random.Generator] = None):
        self.K = K
        self.rng = rng if rng is not None else np.random.default_rng()
        self.counts = np.zeros(K, dtype=int)
        self.sums   = np.zeros(K, dtype=float)

    def reset_stats(self):
        self.counts[:] = 0
        self.sums[:]   = 0.0

    def update(self, arm: int, reward: float):
        self.counts[arm] += 1
        self.sums[arm]   += reward

    @property
    def means(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.sums / np.maximum(self.counts, 1)

    def select_arm(self, t: int) -> int:
        raise NotImplementedError

### TASK 2: Make changes here to implement your policy ###
class StudentPolicy(Policy):
    """
    Implement your own algorithm here.
    Replace select_arm with your strategy.
    Currently it has a simple implementation of the epsilon greedy strategy.
    Change this to implement your algorithm for the problem.
    """
    def __init__(self, K: int, H0: int = 100, rng: Optional[np.random.Generator] = None):
        super().__init__(K, rng)
        #self.eps = 0.1
        self.gamma=self.K-1   #Either use the gamma version or the version with c and b
        self.h=np.full(K,H0)
        self.c=2*self.K-2
        self.b=2*self.K-2
    def select_arm(self, t: int) -> int:
        for a in range(self.K):
            if self.counts[a] == 0:
                return a
        
        means=self.means
        global_means=np.sum(self.sums)/np.sum(self.counts)  #average damage across all doors
        #Using the shrinkage formula of Clevenson Zidek
        shrink_factor=(1-((self.gamma+self.K-1)/(np.sum(self.sums/self.counts)+self.gamma+self.K-1))) #Either use the gamma version of the version with c and b
        #shrink_factor=(1-(self.c/(np.sum(self.means)+self.b)))
        lam_hats = global_means + shrink_factor * (means - global_means) #shrinkage towards the average damage across all doors
        lam_hats = np.clip(lam_hats, 1e-9, 100.0)
        exp_hits = self.h / lam_hats #minimize expected hits (current_strength_i/current_mean_estimate_i)
        return np.argmin(exp_hits)
    def update(self, arm: int, reward: float):
        super().update(arm, reward)
        self.h[arm] -= reward
