# CSE 445 – Assignment #3 – Problem #1: Q-Learning in a 2×2 GridWorld

## a) Basic Reinforcement Learning terms (5 points)

**i) State** – A description of the situation the agent is in at a given moment. It holds all the information the agent needs to choose what to do next. In this GridWorld, a state is simply the cell the agent is standing in, for example (0, 0).

**ii) Action** – A choice the agent can make in a state, which may change the state. Here the actions are UP, DOWN, LEFT and RIGHT. If an action would take the agent off the grid, the agent stays where it is.

**iii) Reward** – A number the environment gives back after each action, telling the agent how good that step was. The agent's aim is to collect as much (discounted) reward as possible over time. Here the reward is +1 for entering the goal (1, 1) and 0 for every other move.

**iv) Policy** – The agent's rule for choosing actions: a mapping from each state to an action (or to a probability over actions), written π(s). The optimal policy π\*(s) is the one that gives the highest expected discounted return from every state.

## b) Size of the problem (5 points)

- Number of states: 2 × 2 = **4** — (0,0), (0,1), (1,0), (1,1). One of these, (1,1), is terminal.
- Actions per state: **4** — UP, DOWN, LEFT, RIGHT.
- Q-table dimension: **4 × 4 = 16** entries (one value for each state–action pair). The row for the terminal state (1,1) always stays 0, because no future reward is possible after the episode ends.

## c) The Q-learning (Bellman) update rule (10 points)

$$Q(s,a) \leftarrow Q(s,a) + \alpha\big[\,r + \gamma \max_{a'} Q(s',a') - Q(s,a)\,\big]$$

| Term | Meaning |
|---|---|
| Q(s, a) | Current estimate of the expected discounted return of taking action a in state s and then acting optimally. |
| α (learning rate, here 0.1) | How far the old estimate is moved toward the new target in one update. α = 0 means no learning; α = 1 means the old value is thrown away. A small α gives stable averaging over noisy experience. |
| r | The immediate reward received after taking a in s (here +1 on entering the goal, otherwise 0). |
| γ (discount factor, here 0.9) | How much future reward is worth compared with immediate reward. A reward k steps in the future is weighted by γᵏ. γ < 1 makes the agent prefer shorter paths and keeps the sums finite. |
| s′ | The next state reached after taking a in s. |
| max over a′ of Q(s′, a′) | The value of the best action available in the next state. Using the max (not the action actually taken next) makes Q-learning **off-policy**: it learns the optimal policy even while it explores. For a terminal s′ this term is 0. |
| r + γ max Q(s′, a′) | The **TD target** – a one-step sample estimate of the true value of (s, a). |
| [r + γ max Q(s′, a′) − Q(s, a)] | The **temporal-difference (TD) error** – the gap between the new target and the current estimate. The update moves Q(s, a) a fraction α of the way across this gap. |

## d) Implementation (20 points)

See `q_learning_gridworld.py`. It meets every requirement:

1. Q-table of shape 4 × 4 initialised with zeros.
2. ε-greedy action selection with α = 0.1 and γ = 0.9. ε decays from 1.0 to 0.1 (multiplied by 0.99 per episode). Ties between equal Q-values are broken at random.
3. Trained for 500 episodes, recording steps and total reward per episode (summary printed every 100 episodes; learning curve saved to `learning_curve.png`).
4. Final Q-table printed at the end.

**Note on the grid layout.** The drawing places (0,0) bottom-left, (1,0) bottom-right, (0,1) top-left and (1,1) top-right. So UP increases the second index and RIGHT increases the first index. A move off the grid leaves the agent in place.

**Note on ε.** A fixed ε = 0.1 was tried first. Because the agent always starts at (0,0) and quickly learns to go UP, it then hardly ever visits (1,0), so the Q-values of (1,0) stayed far from correct. A decaying ε (allowed by the assignment) explores heavily at the start and fixes this.

**Output (seed = 42):**

```
Training progress (average steps to reach goal):
  Episodes   1-100: avg steps = 4.07, avg reward = 1.00
  Episodes 101-200: avg steps = 2.42, avg reward = 1.00
  Episodes 201-300: avg steps = 2.12, avg reward = 1.00
  Episodes 301-400: avg steps = 2.16, avg reward = 1.00
  Episodes 401-500: avg steps = 2.12, avg reward = 1.00

Final learned Q-table:
State          UP     DOWN     LEFT    RIGHT
(0, 0)     0.9000   0.7190   0.7966   0.8206
(0, 1)     0.8678   0.7668   0.8131   1.0000
(1, 0)     0.9775   0.4280   0.4254   0.3789
(1, 1)     0.0000   0.0000   0.0000   0.0000  (goal, terminal)
```

The average episode length falls from about 4 steps (random exploration) toward the optimum of 2 steps. It stays a little above 2 because ε never drops below 0.1, so about 1 move in 10 is still random.

## e) Optimal policy and check against γᵏ (10 points)

Taking π\*(s) = argmax over a of Q(s, a) from the learned table:

| State | π\*(s) | Learned max Q | Path to goal |
|---|---|---|---|
| (0, 0) | **UP** (RIGHT is equally optimal in theory) | 0.9000 | (0,0) → (0,1) → (1,1), 2 steps |
| (0, 1) | **RIGHT** | 1.0000 | (0,1) → (1,1), 1 step |
| (1, 0) | **UP** | 0.9775 | (1,0) → (1,1), 1 step |

**Theoretical values.** The only reward is +1 on the final step, so an optimal path of n steps is worth γⁿ⁻¹ = γᵏ, where k = n − 1 is the number of steps after the first:

- (0,1) and (1,0): one step to goal, k = 0 → Q\* = γ⁰ = **1.0**
- (0,0): two steps to goal, k = 1 → Q\* = γ¹ = **0.9**

For example, for (0,0) with UP: Q\* = 0 + 0.9 × Q\*((0,1), RIGHT) = 0.9 × 1 = 0.9.

| State | Theory γᵏ | Learned | Error |
|---|---|---|---|
| (0, 1) | 1.0000 | 1.0000 | 0.0000 |
| (1, 0) | 1.0000 | 0.9775 | 0.0225 |
| (0, 0) | 0.9000 | 0.9000 | 0.0000 |

The values for the optimal actions match the theory. (0,1) and (0,0) lie on the path the agent uses most, so they have converged fully. (1,0) is off that path and is visited less often, so it is still 2% short after 500 episodes, but its greedy action (UP) is already correct.

Non-greedy actions (for example DOWN in (1,0)) are further below their theoretical values (full Q\* table computed by value iteration is printed by the script). This is expected: ε-greedy rarely tries poor actions, so their estimates are updated less often. Only the ranking of the best action matters for the policy, and that ranking is correct in every state.

**Reference:** Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), Chapter 6.5 (Q-learning). MIT Press.
