"""
Actor-Critic (A2C)
==================
Combines the best of both worlds:
  - Actor  (Policy)  : decides WHICH action to take — like REINFORCE
  - Critic (Value)   : estimates HOW GOOD a state is — like DQN

The critic's job is to compute the ADVANTAGE:
  A(s, a) = Q(s, a) - V(s)
           = "how much better is this action vs. average?"

In practice we use the TD error as a one-step advantage estimate:
  A(s, a) ≈ r + γ * V(s') - V(s)   ← Temporal Difference error

Why advantage over raw return?
  REINFORCE uses G_t (highly variable). Advantage centers it around 0:
  positive  → this action was BETTER than expected → increase probability
  negative  → this action was WORSE than expected  → decrease probability
  near-zero → as expected → barely change

This dramatically reduces variance compared to REINFORCE.

Network architecture:
  We use a SHARED backbone for actor and critic (efficient feature reuse),
  then two separate heads:
    - Actor head  → action logits → softmax
    - Critic head → scalar state value V(s)

Total loss:
  L = actor_loss + value_coeff * critic_loss - entropy_coeff * entropy

  The entropy bonus encourages exploration: high entropy = more uniform
  action distribution = more exploration.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

try:
    import gymnasium as gym
except ImportError:
    import gym


GAMMA          = 0.99
LR             = 3e-4
VALUE_COEFF    = 0.5    # how much to weight critic loss vs actor loss
ENTROPY_COEFF  = 0.01   # entropy bonus weight (exploration incentive)
N_EPISODES     = 800
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Shared Actor-Critic network ───────────────────────────────────────────────

class ActorCriticNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # Shared layers learn general features
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.actor_head  = nn.Linear(128, action_dim)   # → action logits
        self.critic_head = nn.Linear(128, 1)            # → scalar value V(s)

    def forward(self, x):
        features = self.shared(x)
        logits = self.actor_head(features)
        value  = self.critic_head(features).squeeze(-1)
        return logits, value

    def get_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        logits, value = self(state_t)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action), dist.entropy(), value.squeeze()


# ── A2C Agent ─────────────────────────────────────────────────────────────────

class A2CAgent:
    def __init__(self, state_dim, action_dim):
        self.net = ActorCriticNetwork(state_dim, action_dim).to(DEVICE)
        self.optimizer = optim.Adam(self.net.parameters(), lr=LR)

    def compute_returns(self, rewards, last_value, dones):
        """Compute discounted returns, bootstrapping from last_value."""
        R = last_value
        returns = []
        for r, done in zip(reversed(rewards), reversed(dones)):
            R = r + GAMMA * R * (1 - done)
            returns.insert(0, R)
        return torch.FloatTensor(returns).to(DEVICE)

    def update(self, log_probs, entropies, values, rewards, dones, last_value):
        returns = self.compute_returns(rewards, last_value, dones)
        values  = torch.stack(values)
        log_probs = torch.stack(log_probs)
        entropies = torch.stack(entropies)

        # Advantage = how much better than the critic's expectation
        advantages = returns - values.detach()

        # Actor loss: push log-prob up for high-advantage actions
        actor_loss  = -(log_probs * advantages).mean()

        # Critic loss: make V(s) more accurate (MSE against discounted return)
        critic_loss = F.mse_loss(values, returns)

        # Entropy bonus: prevent policy collapse (maintain exploration)
        entropy_loss = -entropies.mean()

        total_loss = actor_loss + VALUE_COEFF * critic_loss + ENTROPY_COEFF * entropy_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
        self.optimizer.step()

        return actor_loss.item(), critic_loss.item()


# ── Training ──────────────────────────────────────────────────────────────────

def train():
    env = gym.make("CartPole-v1")
    state_dim  = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = A2CAgent(state_dim, action_dim)

    rewards_history = []
    print(f"Training A2C on CartPole | device={DEVICE}\n")

    for ep in range(N_EPISODES):
        state, _ = env.reset()
        log_probs, entropies, values = [], [], []
        rewards, dones = [], []
        total_reward = 0

        while True:
            action, log_prob, entropy, value = agent.net.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            log_probs.append(log_prob)
            entropies.append(entropy)
            values.append(value)
            rewards.append(reward)
            dones.append(float(done))
            total_reward += reward
            state = next_state
            if done:
                break

        # Bootstrap from V(last state) — 0 if episode ended
        with torch.no_grad():
            last_state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            _, last_value = agent.net(last_state_t)
            last_value = last_value.item() * (1 - float(done))

        agent.update(log_probs, entropies, values, rewards, dones, last_value)
        rewards_history.append(total_reward)

        if (ep + 1) % 50 == 0:
            avg = np.mean(rewards_history[-50:])
            print(f"Ep {ep+1:4d} | avg(50): {avg:6.1f}")
            if avg >= 195:
                print(f"  → Solved at episode {ep+1}!")
                break

    env.close()
    return rewards_history


def main():
    rewards = train()
    try:
        import matplotlib.pyplot as plt
        window = 20
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.figure(figsize=(9, 4))
        plt.plot(rewards, alpha=0.3)
        plt.plot(smoothed, linewidth=2, label=f"{window}-ep avg")
        plt.axhline(195, color="green", linestyle="--", label="Solved (195)")
        plt.xlabel("Episode"); plt.ylabel("Total Reward")
        plt.title("Actor-Critic (A2C) on CartPole-v1")
        plt.legend(); plt.tight_layout()
        plt.savefig("05_a2c_results.png", dpi=120)
        plt.show()
        print("Saved 05_a2c_results.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
