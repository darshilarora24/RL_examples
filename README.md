# Reinforcement Learning Examples

A progression of RL algorithms from scratch, each with detailed explanations.

## Setup

```bash
pip install numpy matplotlib torch gymnasium
```

---

## Examples (run in order)

### 1. Multi-Armed Bandit — `01_multi_armed_bandit.py`
**The simplest RL problem.** No states — just choose which slot machine to pull.

| Concept | Explanation |
|---------|-------------|
| Exploration vs Exploitation | The core tension in RL |
| Greedy | Always pick best known arm — gets stuck early |
| ε-Greedy | Explore randomly with probability ε |
| UCB | Explore arms that are statistically uncertain |

**Run:** `python 01_multi_armed_bandit.py`

---

### 2. Q-Learning on GridWorld — `02_q_learning_gridworld.py`
**Tabular RL with states.** Navigate a grid from Start to Goal.

| Concept | Explanation |
|---------|-------------|
| Q-table | Q[state][action] = expected future reward |
| Bellman equation | Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') − Q(s,a)] |
| TD error | How wrong was our prediction? |
| ε-decay | Explore early, exploit later |

**Run:** `python 02_q_learning_gridworld.py`

---

### 3. Deep Q-Network (DQN) — `03_deep_q_network.py`
**Q-learning with a neural network.** Solves CartPole (continuous states).

| Concept | Explanation |
|---------|-------------|
| Q-Network | Neural net replaces Q-table for large state spaces |
| Experience Replay | Random sampling from past transitions |
| Target Network | Frozen Q-net copy for stable targets |
| Gradient clipping | Prevents exploding gradients |

**Requires:** `torch`  
**Run:** `python 03_deep_q_network.py`

---

### 4. REINFORCE (Policy Gradient) — `04_policy_gradient_reinforce.py`
**Learn the policy directly** instead of a value function.

| Concept | Explanation |
|---------|-------------|
| Policy network | π(a\|s; θ) — outputs action probabilities |
| Log-prob gradient | ∇log π(a\|s) · G_t |
| Discounted return G_t | Sum of discounted future rewards |
| Baseline / normalization | Reduces variance dramatically |

**Run:** `python 04_policy_gradient_reinforce.py`

---

### 5. Actor-Critic (A2C) — `05_actor_critic.py`
**Best of both worlds:** policy gradient (actor) + value function (critic).

| Concept | Explanation |
|---------|-------------|
| Actor | Policy network — chooses actions |
| Critic | Value network — estimates V(s) |
| Advantage | A = r + γV(s') − V(s) — "better than expected?" |
| Entropy bonus | Prevents premature policy collapse |
| Shared backbone | Single network, two heads (efficient) |

**Run:** `python 05_actor_critic.py`

---

## Algorithm Comparison

```
Bandit       →  No state, just action selection
Q-Learning   →  Discrete states + actions, tabular
DQN          →  Continuous states, discrete actions, off-policy
REINFORCE    →  Any action space, on-policy, high variance
A2C          →  Any action space, on-policy, lower variance
PPO          →  Like A2C but clips updates (most popular in practice)
```

## Key Equations

```
TD error:     δ = r + γ·V(s') - V(s)
Q-update:     Q(s,a) ← Q(s,a) + α·[r + γ·max Q(s',a') - Q(s,a)]
PG theorem:   ∇J(θ) = E[∇log π(a|s;θ) · G_t]
Advantage:    A(s,a) = Q(s,a) - V(s)  ≈  δ  (TD error)
```
