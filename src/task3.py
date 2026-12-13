"""
Task 3: Optimized KL-UCB Implementation

This file implements both standard and optimized KL-UCB algorithms for multi-armed bandits.
The optimized version aims to reduce computational overhead while maintaining good regret performance.
"""

import math
import numpy as np
import matplotlib.pyplot as plt

# ------------------ Base Algorithm Class ------------------

class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
    
    def give_pull(self):
        raise NotImplementedError
    
    def get_reward(self, arm_index, reward):
        raise NotImplementedError

# ------------------ KL-UCB utilities ------------------
## You can define other helper functions here if needed
def kl(value,q):
    q = min(max(q, 1e-12), 1 - 1e-12)
    if value == 1.0:
        return -math.log(q)
    if value == 0.0:
        return -math.log(1 - q)
    return value*math.log(value/q) + (1-value)*math.log((1-value)/(1-q))

def kl_derivative(value,q):
    q = min(max(q, 1e-12), 1 - 1e-12)
    if value == 1.0:
        return -1/q
    if value == 0.0:
        return 1/(1-q)
    return -value/q + (1-value)/(1-q)

def target_numerator(total_counts,c=3):
    return math.log(total_counts) + c * math.log(max(3.0, math.log(total_counts)))

def rhs(target,count):
    return target / count


def kl_ucb(value, count, target_numerator, c=3, iters=25, tol=1e-6, q0=None):   #Newton Raphson based KL ucb solver
    target = rhs(target_numerator, count)
    if q0 is None:
        q = min(max((value + 1) / 2, 1e-12), 1 - 1e-12)
    else:
        q = min(max(q0, value + 1e-12), 1 - 1e-12)
    for _ in range(iters):
        kld = kl(value, q)
        if abs(kld - target) < tol:
            break
        kld_der = kl_derivative(value, q)
        q = q - (kld - target) / max(kld_der, 1e-12)    #Newton Raphson update step
        q = min(max(q, value + 1e-12), 1 - 1e-12)
    return q



# ------------------ Optimized KL-UCB Algorithm ------------------

class KL_UCB_Optimized(Algorithm):
    """
    Optimized KL-UCB algorithm that reduces computation while maintaining identical regret.
    This implements a batched KL-UCB with exponential+binary search for safe pulls of the current best arm.
    """
    ## You can define other functions also in the class if needed
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # can initialize member variables here
        #START EDITING HERE
        self.total_counts=0
        self.counts=np.zeros(num_arms)
        self.values=np.zeros(num_arms)
        self.kl_ucb_values=np.zeros(num_arms)
        self.q_cache = [None] * num_arms  #Cached solutions for faster convergence of Newton Raphson
        self.current_best = None
        self.remaining_pulls = 0
        self.horizon = horizon
        self.c=1.5
        #END EDITING HERE
    def compute_safe_batch(self, best_arm,c=3):  #Compute the number of pulls the current best arm will be pulled consecutively
        max_batch = self.horizon - self.total_counts
        mu_best = self.values[best_arm]
        n_best = self.counts[best_arm]
        #best_order = np.argsort(-self.values)   #Check in the order of best possible candidates for faster termination
        best_order = np.argsort(-self.kl_ucb_values)  #Check in the order of best possible candidates for faster termination
        def is_safe(batch,best_order=best_order): #Check if the batch size is safe
            target_num_future = target_numerator(self.total_counts + batch, c=c)
            ucb_best = kl_ucb(mu_best, n_best+batch, target_num_future, q0=self.q_cache[best_arm]) #Best arm's future UCB
            state=True
            for j in best_order:
                if j == best_arm:
                    continue
                ucb_candidate=kl_ucb(self.values[j], self.counts[j], target_num_future, q0=self.q_cache[j]) #Compute candidate future UCBs
                if ucb_best < ucb_candidate:
                    state=False #Terminate if is not safe
                    break
            return state
        #Exponential search for upper bound of batch size
        low, high = 0, 1
        while high <= max_batch and is_safe(high):
            low = high
            high *= 2
        high = min(high, max_batch)
        #Binary search in the interval
        while low+1 < high:
            mid = (low + high)//2
            if is_safe(mid):
                low = mid
            else:
                high = mid
        return low if low > 0 else 1
    def give_pull(self):
        #START EDITING HERE
        #give every arm a pull
        if self.total_counts < self.num_arms:
            arm = self.total_counts
            return arm
        #If it is safe to pull current best arm, pull it
        if self.remaining_pulls > 0:
            self.remaining_pulls -= 1
            return self.current_best
        #For the first few pulls do normal KL ucb to get reliable estimates of empirical mean
        if self.total_counts < self.horizon / 10:
            target_num = target_numerator(self.total_counts,c=self.c)
            for i in range(self.num_arms):
                q0 = self.q_cache[i]
                q_val = kl_ucb(self.values[i], self.counts[i], target_num, q0=q0)
                self.kl_ucb_values[i] = q_val
                self.q_cache[i] = q_val
            arm = np.argmax(self.kl_ucb_values)
            self.current_best = arm
            #self.remaining_pulls = max(1,int(math.log(self.total_counts+1))) - 1   ###tested a logarithmic batch size
            return arm
        else:
            #Compute standard UCBs first
            target_num = target_numerator(self.total_counts,c=self.c)
            for i in range(self.num_arms):
                q0 = self.q_cache[i]
                q_val = kl_ucb(self.values[i], self.counts[i], target_num, q0=q0)
                self.kl_ucb_values[i] = q_val
                self.q_cache[i] = q_val
            arm = np.argmax(self.kl_ucb_values)
            self.current_best = arm
            #Compute safe batch size for this arm
            batch_size = self.compute_safe_batch(arm,c=self.c)
            self.remaining_pulls = batch_size-1
            #self.remaining_pulls = max(1,int(math.log(self.total_counts+1))) - 1   ###tested a logarithmic batch size
            #self.remaining_pulls=0
            return arm
        #END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        #START EDITING HERE
        self.total_counts+=1
        self.counts[arm_index]+=1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value
        #END EDITING HERE


# ------------------ Bonus KL-UCB Algorithm (Optional - 1 bonus mark) ------------------
def kl_bern_hidden(p, q, eps=1e-12):
    """KL divergence between Bernoulli(p) and Bernoulli(q)."""
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

def kl_ucb_index_hidden(emp_mean, n, t, c=3.0, tol=1e-6, max_iter=25):
    """Compute KL-UCB index for Bernoulli with binary search."""
    if n == 0:
        return 1.0
    beta = (math.log(t) + c * math.log(max(math.log(max(t, 2)), 1.0000001))) / n
    lo, hi = emp_mean, 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if kl_bern_hidden(emp_mean, mid) > beta:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)

class KL_UCB_Bonus(Algorithm):
    """
    BONUS ALGORITHM (Optional - 1 bonus mark)
    
    This algorithm must produce EXACTLY IDENTICAL regret trajectories to KL_UCB_Standard
    while achieving significant speedup. Students implementing this will earn 1 bonus mark.
    
    Requirements for bonus:
    - Must produce identical regret trajectories (checked with strict tolerance)
    - Must achieve specified speedup thresholds on bonus testcases
    - Must include detailed explanation in report
    """
    # You can define other functions also in the class if needed

    ## You can define other functions also in the class if needed
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # can initialize member variables here
        #START EDITING HERE
        self.t = 0 #I aligned my implementation with autograder.py's code
        self.counts = np.zeros(num_arms, dtype=int)
        self.successes = np.zeros(num_arms, dtype=float)
        self.kl_ucb_values=np.zeros(num_arms)
        self.q_cache = [None] * num_arms  #Cached solutions for faster convergence of Newton Raphson ##No use here
        self.current_best = None
        self.remaining_pulls = 0
        self.horizon = horizon
        self.c=3.0  # c=3 in autograder.py
        #END EDITING HERE
    
    def compute_safe_batch_worst_case(self, best_arm,c=3):
        '''Compute the number of pulls the current best arm will be pulled 
        consecutively in the worst case scenario'''
        max_batch = self.horizon - self.t
        current_successes = self.successes[best_arm]
        n_best = self.counts[best_arm]
        best_order = np.argsort(-self.kl_ucb_values)  #Check in the order of best possible candidates for faster termination
        def is_safe_worst(batch,best_order=best_order): #Check if the batch size is safe
            future_t = self.t + batch  # Use future time for target calculation
            # Worst case: all future rewards are 0
            worst_case_successes = current_successes
            worst_case_counts = n_best + batch
            worst_case_emp_mean = worst_case_successes / worst_case_counts #Worst case mean
            ucb_best = kl_ucb_index_hidden(worst_case_emp_mean, worst_case_counts, future_t, c) #Best arm's future UCB
            state=True
            for j in best_order:
                if j == best_arm or self.counts[j] == 0:
                    continue
                other_emp_mean = self.successes[j] / self.counts[j]
                ucb_candidate = kl_ucb_index_hidden(other_emp_mean, self.counts[j], future_t, c) #Compute candidate future UCBs
                if ucb_best < ucb_candidate:
                    state=False #Terminate if is not safe
                    break
            return state
        #Exponential search for upper bound of batch size
        low, high = 0, 1
        while high <= max_batch and is_safe_worst(high):
            low = high
            high *= 2
        high = min(high, max_batch)
        #Binary search in the interval
        while low+1 < high:
            mid = (low + high)//2
            if is_safe_worst(mid):
                low = mid
            else:
                high = mid
        return low if low > 0 else 1
 
    def give_pull(self):    #I aligned my implementation with autograder.py's code
        #START EDITING HERE
        self.t += 1
        #give every arm a pull
        # if self.total_counts < self.num_arms:
        #     arm = self.total_counts
        #     return arm
        for arm in range(self.num_arms):
            if self.counts[arm] == 0:
                return arm
        #If it is safe to pull current best arm, pull it
        if self.remaining_pulls > 0:
            self.remaining_pulls -= 1
            return self.current_best
        for i in range(self.num_arms):
            emp_mean = self.successes[i] / self.counts[i]
            q_val = kl_ucb_index_hidden(emp_mean, self.counts[i], self.t, self.c)
            self.kl_ucb_values[i] = q_val
            self.q_cache[i] = q_val
        arm = np.argmax(self.kl_ucb_values)
        self.current_best = arm
        #Worst case batch computation
        batch_size = self.compute_safe_batch_worst_case(arm,c=self.c)
        self.remaining_pulls = batch_size-1
        return arm
        #END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        #START EDITING HERE
        self.counts[arm_index] += 1
        self.successes[arm_index] += reward
        #END EDITING HERE