"""
Deep Q-Network (DQN) on CartPole
=================================
Q-tables break down when state space is huge (continuous positions, velocities).
DQN replaces the Q-table with a neural network: Q(s, a; θ).

Key DQN innovations over vanilla Q-learning:
  1. Experience Replay   — store (s, a, r, s') tuples; sample randomly to break
                           temporal correlations that destabilize training.
  2. Target Network      — a frozen copy of Q updated every N steps. Without it,
                           we're chasing a moving target (unstable).

CartPole task:
  - State:  [cart position, cart velocity, pole angle, pole angular velocity]
  - Action: push cart LEFT or RIGHT
  - Reward: +1 every timestep the pole stays upright
  - Done:   pole tilts >12° or cart moves >2.4 units
  - Solved: average reward ≥ 195 over 100 episodes

Requires: pip install gymnasium torch
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

try:
    import gymnasium as gym
except ImportError:
    import gym

# ── Hyperparameters ───────────────────────────────────────────────────────────
LR             = 1e-3     # Adam learning rate
GAMMA          = 0.99     # discount factor
BUFFER_SIZE    = 10_000   # replay buffer capacity
BATCH_SIZE     = 64
EPSILON_START  = 1.0
EPSILON_END    = 0.01
EPSILON_DECAY  = 0.995
TARGET_UPDATE  = 10       # sync target network every N episodes
N_EPISODES     = 500

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Neural network: maps state → Q-values for all actions ─────────────────────

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.net(x)

# ── Replay buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    """Stores transitions; random sampling breaks temporal correlation."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)).to(DEVICE),
            torch.LongTensor(actions).to(DEVICE),
            torch.FloatTensor(rewards).to(DEVICE),
            torch.FloatTensor(np.array(next_states)).to(DEVICE),
            torch.FloatTensor(dones).to(DEVICE),
        )

    def __len__(self):
        return len(self.buffer)

# ── DQN Agent ─────────────────────────────────────────────────────────────────

class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.action_dim = action_dim
        self.epsilon = EPSILON_START

        self.q_net      = QNetwork(state_dim, action_dim).to(DEVICE)   # online net
        self.target_net = QNetwork(state_dim, action_dim).to(DEVICE)   # frozen copy
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=LR)
        self.buffer    = ReplayBuffer(BUFFER_SIZE)
        self.loss_fn   = nn.MSELoss()

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            return int(self.q_net(state_t).argmax().item())

    def train_step(self):
        if len(self.buffer) < BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(BATCH_SIZE)

        # Current Q-values for taken actions
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target: r + γ * max Q_target(s', a')  (0 if terminal)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            targets = rewards + GAMMA * next_q * (1 - dones)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping prevents exploding gradients
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()

    def sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

# ── Training ──────────────────────────────────────────────────────────────────

def train():
    env = gym.make("CartPole-v1")
    state_dim  = env.observation_space.shape[0]   # 4
    action_dim = env.action_space.n               # 2
    agent = DQNAgent(state_dim, action_dim)

    rewards_history = []
    print(f"Training DQN on CartPole | device={DEVICE}\n")

    for ep in range(N_EPISODES):
        state, _ = env.reset()
        total_reward = 0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.buffer.push(state, action, reward, next_state, float(done))
            agent.train_step()

            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        if (ep + 1) % TARGET_UPDATE == 0:
            agent.sync_target()

        rewards_history.append(total_reward)

        if (ep + 1) % 50 == 0:
            avg = np.mean(rewards_history[-50:])
            print(f"Ep {ep+1:4d} | avg(50): {avg:6.1f} | ε={agent.epsilon:.3f}")
            if avg >= 195:
                print(f"\n*** Solved at episode {ep+1}! ***")
                break

    env.close()

    # Plot training curve
    try:
        import matplotlib.pyplot as plt
        window = 20
        smoothed = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
        plt.figure(figsize=(9, 4))
        plt.plot(rewards_history, alpha=0.3, label="Episode reward")
        plt.plot(smoothed, linewidth=2, label=f"{window}-ep moving avg")
        plt.axhline(195, color="green", linestyle="--", label="Solved threshold (195)")
        plt.xlabel("Episode"); plt.ylabel("Total Reward")
        plt.title("DQN on CartPole-v1")
        plt.legend(); plt.tight_layout()
        plt.savefig("03_dqn_results.png", dpi=120)
        plt.show()
        print("Saved plot to 03_dqn_results.png")
    except ImportError:
        pass

    return agent, rewards_history


if __name__ == "__main__":
    train()
