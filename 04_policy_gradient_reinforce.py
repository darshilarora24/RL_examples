"""
REINFORCE — Policy Gradient Algorithm
=======================================
DQN learns a VALUE function and extracts a policy from it (greedy).
Policy gradient methods learn the POLICY DIRECTLY: π(a|s; θ).

The key insight (Policy Gradient Theorem):
  ∇J(θ) = E[ ∇log π(a|s; θ) * G_t ]

  Where G_t = discounted return from timestep t.

  Intuition: "If action a in state s led to high return, increase its
  probability. If it led to low return, decrease it."

REINFORCE algorithm:
  1. Run full episode using current policy
  2. Compute G_t for each timestep (discounted sum of future rewards)
  3. Update θ: θ ← θ + α * G_t * ∇log π(a_t | s_t; θ)

Advantage: works with continuous action spaces naturally.
Downside:  HIGH VARIANCE — one bad episode can hurt training a lot.
Fix:       subtract a baseline (e.g., mean return) to reduce variance.

We implement both:
  - REINFORCE (vanilla)
  - REINFORCE with baseline
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    import gymnasium as gym
except ImportError:
    import gym

GAMMA   = 0.99
LR      = 3e-3
N_EPISODES = 1000
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Policy network: maps state → action probabilities ─────────────────────────

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        logits = self.net(x)
        return torch.softmax(logits, dim=-1)   # probability distribution over actions


# ── REINFORCE agent ───────────────────────────────────────────────────────────

class REINFORCEAgent:
    def __init__(self, state_dim, action_dim, use_baseline=False):
        self.use_baseline = use_baseline
        self.policy = PolicyNetwork(state_dim, action_dim).to(DEVICE)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LR)

        # Running mean baseline to reduce variance
        self.baseline = 0.0
        self.baseline_decay = 0.99

    def select_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        probs = self.policy(state_t)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)  # log π(a|s)
        return action.item(), log_prob

    def compute_returns(self, rewards):
        """Compute discounted returns G_t = r_t + γ*r_{t+1} + γ²*r_{t+2} + ..."""
        G = 0
        returns = []
        for r in reversed(rewards):
            G = r + GAMMA * G
            returns.insert(0, G)
        returns = torch.FloatTensor(returns).to(DEVICE)

        if self.use_baseline:
            # Normalizing returns (zero mean, unit variance) significantly
            # reduces gradient variance — one of the most impactful tricks
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        return returns

    def update(self, log_probs, rewards):
        returns = self.compute_returns(rewards)

        # Policy gradient loss: -E[log π(a|s) * G_t]
        # (negative because optimizers minimize, but we want to maximize)
        loss = 0
        for log_p, G in zip(log_probs, returns):
            loss -= log_p * G   # gradient ASCENT on expected return

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
        self.optimizer.step()
        return loss.item()


# ── Training ──────────────────────────────────────────────────────────────────

def run_agent(name, use_baseline, n_episodes=N_EPISODES):
    env = gym.make("CartPole-v1")
    state_dim  = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = REINFORCEAgent(state_dim, action_dim, use_baseline=use_baseline)

    rewards_history = []
    print(f"\n{'='*50}")
    print(f"Training {name}")
    print(f"{'='*50}")

    for ep in range(n_episodes):
        state, _ = env.reset()
        log_probs, rewards = [], []

        # Collect one full episode
        while True:
            action, log_prob = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            state = next_state
            if terminated or truncated:
                break

        # Update policy using the entire episode
        agent.update(log_probs, rewards)
        total_reward = sum(rewards)
        rewards_history.append(total_reward)

        if (ep + 1) % 100 == 0:
            avg = np.mean(rewards_history[-100:])
            print(f"Ep {ep+1:4d} | avg(100): {avg:6.1f}")
            if avg >= 195:
                print(f"  → Solved!")
                break

    env.close()
    return rewards_history


def main():
    vanilla_rewards  = run_agent("REINFORCE (vanilla)",     use_baseline=False)
    baseline_rewards = run_agent("REINFORCE + baseline",    use_baseline=True)

    try:
        import matplotlib.pyplot as plt
        window = 30

        def smooth(x):
            return np.convolve(x, np.ones(window)/window, mode='valid')

        plt.figure(figsize=(10, 4))
        plt.plot(vanilla_rewards,  alpha=0.2, color="steelblue")
        plt.plot(smooth(vanilla_rewards),  color="steelblue", linewidth=2, label="Vanilla REINFORCE")
        plt.plot(baseline_rewards, alpha=0.2, color="coral")
        plt.plot(smooth(baseline_rewards), color="coral",     linewidth=2, label="REINFORCE + baseline")
        plt.axhline(195, color="green", linestyle="--", label="Solved (195)")
        plt.xlabel("Episode"); plt.ylabel("Total Reward")
        plt.title("REINFORCE on CartPole-v1")
        plt.legend(); plt.tight_layout()
        plt.savefig("04_reinforce_results.png", dpi=120)
        plt.show()
        print("\nSaved 04_reinforce_results.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
