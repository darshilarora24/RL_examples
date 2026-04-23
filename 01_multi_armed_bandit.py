"""
Multi-Armed Bandit - The Simplest RL Problem
=============================================
Imagine you're at a casino with N slot machines (bandits). Each machine pays
out a reward drawn from some unknown distribution. Your goal: maximize total
reward by figuring out which machines are best WITHOUT wasting too many pulls
on bad ones.

Core tension: EXPLORATION vs EXPLOITATION
  - Exploit: pull the arm you think is best right now
  - Explore: try other arms to discover if they're better

We compare three strategies:
  1. Greedy        — always exploit (no exploration)
  2. Epsilon-Greedy — explore with probability epsilon
  3. UCB (Upper Confidence Bound) — explore arms that are uncertain
"""

import numpy as np
import matplotlib.pyplot as plt


class MultiArmedBandit:
    """Environment: 10 slot machines with fixed (but unknown to agent) means."""

    def __init__(self, n_arms=10, seed=42):
        rng = np.random.default_rng(seed)
        # True reward means for each arm — agent doesn't see these
        self.true_means = rng.normal(0, 1, n_arms)
        self.n_arms = n_arms

    def pull(self, arm):
        """Pull arm i → get a noisy reward around its true mean."""
        return np.random.normal(self.true_means[arm], 1.0)

    @property
    def best_arm(self):
        return int(np.argmax(self.true_means))


class GreedyAgent:
    """Always picks the arm with the highest estimated mean. Never explores."""

    def __init__(self, n_arms):
        self.q = np.zeros(n_arms)       # estimated value per arm
        self.counts = np.zeros(n_arms)  # how many times each arm was pulled

    def select_arm(self):
        return int(np.argmax(self.q))

    def update(self, arm, reward):
        self.counts[arm] += 1
        # Incremental mean update: Q_new = Q_old + (reward - Q_old) / n
        self.q[arm] += (reward - self.q[arm]) / self.counts[arm]


class EpsilonGreedyAgent:
    """With probability epsilon, explore randomly; otherwise exploit best arm."""

    def __init__(self, n_arms, epsilon=0.1):
        self.epsilon = epsilon
        self.q = np.zeros(n_arms)
        self.counts = np.zeros(n_arms)
        self.n_arms = n_arms

    def select_arm(self):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_arms)   # explore
        return int(np.argmax(self.q))               # exploit

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.q[arm] += (reward - self.q[arm]) / self.counts[arm]


class UCBAgent:
    """
    Upper Confidence Bound: add a bonus to arms that haven't been tried much.

    Formula: Q(a) + c * sqrt(ln(t) / N(a))
      - Q(a): current estimate
      - N(a): times arm 'a' was pulled
      - t:    total pulls so far
      - c:    controls how much to trust uncertainty (higher = more exploration)

    The bonus shrinks as N(a) grows → naturally stops exploring once confident.
    """

    def __init__(self, n_arms, c=2.0):
        self.c = c
        self.q = np.zeros(n_arms)
        self.counts = np.zeros(n_arms)
        self.t = 0
        self.n_arms = n_arms

    def select_arm(self):
        self.t += 1
        # Pull each arm once before using UCB formula
        for a in range(self.n_arms):
            if self.counts[a] == 0:
                return a
        ucb_values = self.q + self.c * np.sqrt(np.log(self.t) / self.counts)
        return int(np.argmax(ucb_values))

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.q[arm] += (reward - self.q[arm]) / self.counts[arm]


def run_experiment(agent, bandit, n_steps=1000):
    rewards = []
    optimal_actions = []
    for _ in range(n_steps):
        arm = agent.select_arm()
        reward = bandit.pull(arm)
        agent.update(arm, reward)
        rewards.append(reward)
        optimal_actions.append(int(arm == bandit.best_arm))
    return np.array(rewards), np.array(optimal_actions)


def main():
    bandit = MultiArmedBandit(n_arms=10)
    print(f"True arm means: {np.round(bandit.true_means, 2)}")
    print(f"Best arm: #{bandit.best_arm} (mean={bandit.true_means[bandit.best_arm]:.2f})\n")

    n_steps = 1000
    n_runs = 200  # average over many runs for smooth curves

    results = {}
    agents_cfg = {
        "Greedy":          lambda: GreedyAgent(10),
        "ε-Greedy (ε=0.1)": lambda: EpsilonGreedyAgent(10, 0.1),
        "UCB (c=2)":       lambda: UCBAgent(10, 2.0),
    }

    for name, make_agent in agents_cfg.items():
        all_rewards = []
        all_optimal = []
        for _ in range(n_runs):
            b = MultiArmedBandit(10)        # fresh bandit each run
            rewards, optimal = run_experiment(make_agent(), b, n_steps)
            all_rewards.append(rewards)
            all_optimal.append(optimal)
        results[name] = {
            "rewards": np.mean(all_rewards, axis=0),
            "optimal": np.mean(all_optimal, axis=0),
        }
        avg_reward = np.mean(all_rewards)
        pct_optimal = np.mean(all_optimal) * 100
        print(f"{name:25s} | avg reward: {avg_reward:.3f} | optimal%: {pct_optimal:.1f}%")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    for name, data in results.items():
        ax1.plot(data["rewards"], label=name)
        ax2.plot(data["optimal"] * 100, label=name)

    ax1.set_title("Average Reward over Time")
    ax1.set_xlabel("Steps"); ax1.set_ylabel("Avg Reward"); ax1.legend()
    ax2.set_title("% Optimal Action over Time")
    ax2.set_xlabel("Steps"); ax2.set_ylabel("% Optimal"); ax2.legend()
    plt.tight_layout()
    plt.savefig("01_bandit_results.png", dpi=120)
    plt.show()
    print("\nSaved plot to 01_bandit_results.png")


if __name__ == "__main__":
    main()
