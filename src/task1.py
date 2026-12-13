"""
NOTE: You are only allowed to edit this file between the lines that say:
    # START EDITING HERE
    # END EDITING HERE

This file contains the base Algorithm class that all algorithms should inherit
from. Here are the method details:
    - __init__(self, num_arms, horizon): This method is called when the class
        is instantiated. Here, you can add any other member variables that you
        need in your algorithm.
    
    - give_pull(self): This method is called when the algorithm needs to
        select an arm to pull. The method should return the index of the arm
        that it wants to pull (0-indexed).
    
    - get_reward(self, arm_index, reward): This method is called just after the 
        give_pull method. The method should update the algorithm's internal
        state based on the arm that was pulled and the reward that was received.
        (The value of arm_index is the same as the one returned by give_pull.)

We have implemented the epsilon-greedy algorithm for you. You can use it as a
reference for implementing your own algorithms.
"""

import numpy as np
import math
# Hint: math.log is much faster than np.log for scalars

class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
    
    def give_pull(self):
        raise NotImplementedError
    
    def get_reward(self, arm_index, reward):
        raise NotImplementedError

# Example implementation of Epsilon Greedy algorithm
class Eps_Greedy(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # Extra member variables to keep track of the state
        self.eps = 0.1
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
    
    def give_pull(self):
        if np.random.random() < self.eps:
            return np.random.randint(self.num_arms)
        else:
            return np.argmax(self.values)
    
    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value


# START EDITING HERE
# You can use this space to define any helper functions that you need
def kl(value,q):
    if value==1:  #Edgecases
        return math.log(1/q)
    if value==0:
        return math.log(1/(1-q))
    else:
        return value*math.log(value/q)+(1-value)*math.log((1-value)/(1-q))

def ucb_kl(value,count,total_counts,c=1,iters=100,tol=1e-4): #Binary search based KL UCB calculator
    # Actually c<3 performs better than c=3 and gives better regret.
    low = value
    high = 1
    for i in range(iters):
        if high - low < tol:
            break
        mid = (low + high) / 2
        if kl(value, mid) > (math.log(max(1,total_counts)) + c * math.log(math.log(max(2,total_counts)))) / max(1,count):  #log(log(1)) is undefined.
            high = mid
        else:
            low = mid
    return high

# END EDITING HERE

class UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.total_counts=0
        self.counts=np.zeros(num_arms)
        self.values=np.zeros(num_arms)
        self.ucb_values=np.zeros(num_arms)
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        if self.total_counts<self.num_arms:
            return self.total_counts
        else:
            for i in range(self.num_arms):
                self.ucb_values[i]=self.values[i]+np.sqrt((2*math.log(max(1,self.total_counts)))/max(1,self.counts[i]))  #UCB Calculation (math lib used)
            return np.argmax(self.ucb_values) #Pull arm that maximizes UCB
        # END EDITING HERE  
        
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        self.total_counts+=1
        self.counts[arm_index]+=1 #Update count for the arm selected
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value
        # END EDITING HERE


class KL_UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.total_counts=0
        self.counts=np.zeros(num_arms)
        self.values=np.zeros(num_arms)
        self.kl_ucb_values=np.zeros(num_arms)
        self.c=1
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        if self.total_counts<self.num_arms:
            return self.total_counts
        for i in range(self.num_arms):
            self.kl_ucb_values[i] = ucb_kl(self.values[i], self.counts[i], self.total_counts,self.c) #KL UCB Calculation
        return np.argmax(self.kl_ucb_values)
        # END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        self.total_counts+=1
        self.counts[arm_index]+=1 #Update count for the arm selected
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value
        # END EDITING HERE

class Thompson_Sampling(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.successes=np.zeros(num_arms)
        self.failures=np.zeros(num_arms)
        self.belief_samples=np.zeros(num_arms)
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        # Sample from Beta distribution for each arm
        for i in range(self.num_arms): #numpy function for beta distribution used: https://numpy.org/doc/2.1/reference/random/generated/numpy.random.beta.html
            self.belief_samples[i]=np.random.beta(self.successes[i]+1,self.failures[i]+1) #Sample from belief distribution for each arm
        return np.argmax(self.belief_samples) #Pull arm that gives the highest sample
        # END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        if reward == 1:
            self.successes[arm_index] += 1 #Update success and failure values
        else:
            self.failures[arm_index] += 1
        # END EDITING HERE

