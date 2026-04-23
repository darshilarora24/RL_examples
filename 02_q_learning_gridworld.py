"""
Q-Learning on a GridWorld
=========================
Q-Learning is the foundational model-free RL algorithm. It learns a table
Q[state][action] = "expected future reward if I take this action here".

The Bellman equation drives every update:
  Q(s, a) ← Q(s, a) + α * [r + γ * max_a' Q(s', a') - Q(s, a)]

Breaking it down:
  - Q(s, a)              : current estimate
  - r                    : reward just received
  - γ * max Q(s', a')    : discounted best future value from next state
  - [...]                : "TD error" — how wrong were we?
  - α                    : learning rate — how fast to update

GridWorld:
  S . . . . .
  . # # . . .
  . . . . # .
  . # . . . G

  S = Start, G = Goal, # = Wall
  Reward: +10 at goal, -1 per step (incentivizes short paths), -5 on wall
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Grid definition ──────────────────────────────────────────────────────────
ROWS, COLS = 4, 6
START = (0, 0)
GOAL  = (3, 5)
WALLS = {(1, 1), (1, 2), (2, 4), (3, 1)}

ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # up/down/left/right
ACTION_NAMES = {0: "↑", 1: "↓", 2: "←", 3: "→"}

# ── Environment ───────────────────────────────────────────────────────────────

def is_valid(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS and (r, c) not in WALLS

def step(state, action):
    dr, dc = ACTIONS[action]
    nr, nc = state[0] + dr, state[1] + dc

    if not is_valid(nr, nc):
        nr, nc = state  # bounce back

    next_state = (nr, nc)

    if next_state == GOAL:
        reward, done = +10.0, True
    elif next_state == state:
        reward, done = -5.0, False   # hit a wall
    else:
        reward, done = -1.0, False   # normal move

    return next_state, reward, done

# ── Q-Learning agent ──────────────────────────────────────────────────────────

class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.alpha   = alpha          # learning rate
        self.gamma   = gamma          # discount factor (how much to value future rewards)
        self.epsilon = epsilon        # exploration rate
        self.epsilon_decay = epsilon_decay
        self.epsilon_min   = epsilon_min

        # Q-table: shape (rows, cols, 4 actions)
        self.Q = np.zeros((ROWS, COLS, len(ACTIONS)))

    def select_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(len(ACTIONS))   # explore
        return int(np.argmax(self.Q[state[0], state[1]]))  # exploit

    def update(self, s, a, r, s_next, done):
        current_q = self.Q[s[0], s[1], a]
        if done:
            target = r
        else:
            target = r + self.gamma * np.max(self.Q[s_next[0], s_next[1]])
        # TD update
        self.Q[s[0], s[1], a] += self.alpha * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

# ── Training loop ─────────────────────────────────────────────────────────────

def train(n_episodes=1000):
    agent = QLearningAgent()
    episode_rewards = []
    episode_lengths = []

    for ep in range(n_episodes):
        state = START
        total_reward = 0
        steps = 0

        while steps < 200:   # cap to avoid infinite loops early in training
            action = agent.select_action(state)
            next_state, reward, done = step(state, action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1
            if done:
                break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

        if (ep + 1) % 100 == 0:
            avg_r = np.mean(episode_rewards[-100:])
            print(f"Episode {ep+1:4d} | avg reward (last 100): {avg_r:7.2f} | ε={agent.epsilon:.3f}")

    return agent, episode_rewards, episode_lengths

# ── Visualization ─────────────────────────────────────────────────────────────

def visualize(agent, episode_rewards, episode_lengths):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # 1. Learning curves
    window = 50
    smoothed = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
    axes[0].plot(episode_rewards, alpha=0.3, color="steelblue")
    axes[0].plot(smoothed, color="steelblue", linewidth=2)
    axes[0].set_title("Episode Rewards")
    axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Total Reward")

    smoothed_len = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
    axes[1].plot(episode_lengths, alpha=0.3, color="coral")
    axes[1].plot(smoothed_len, color="coral", linewidth=2)
    axes[1].set_title("Episode Length (steps to goal)")
    axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Steps")

    # 2. Policy grid (greedy actions from learned Q)
    ax = axes[2]
    grid_display = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            if (r, c) in WALLS:
                grid_display[r, c] = -1
    ax.imshow(grid_display, cmap="RdYlGn", vmin=-1, vmax=1)

    for r in range(ROWS):
        for c in range(COLS):
            if (r, c) == GOAL:
                ax.text(c, r, "G", ha="center", va="center", fontsize=14, fontweight="bold")
            elif (r, c) == START:
                ax.text(c, r, "S", ha="center", va="center", fontsize=14, fontweight="bold")
            elif (r, c) in WALLS:
                ax.text(c, r, "#", ha="center", va="center", fontsize=14)
            else:
                best_a = int(np.argmax(agent.Q[r, c]))
                ax.text(c, r, ACTION_NAMES[best_a], ha="center", va="center", fontsize=16)

    ax.set_title("Learned Policy (greedy)")
    ax.set_xticks(range(COLS)); ax.set_yticks(range(ROWS))

    plt.tight_layout()
    plt.savefig("02_qlearning_results.png", dpi=120)
    plt.show()
    print("Saved plot to 02_qlearning_results.png")

    # Print optimal path
    print("\nOptimal path from Q-table:")
    state = START
    path = [state]
    visited = set()
    while state != GOAL and len(path) < 50:
        visited.add(state)
        a = int(np.argmax(agent.Q[state[0], state[1]]))
        ns, _, done = step(state, a)
        path.append(ns)
        if ns in visited:
            print("  (loop detected)")
            break
        state = ns
    print("  " + " → ".join(str(p) for p in path))


if __name__ == "__main__":
    print("Training Q-Learning agent on GridWorld...\n")
    agent, rewards, lengths = train(n_episodes=1000)
    visualize(agent, rewards, lengths)
