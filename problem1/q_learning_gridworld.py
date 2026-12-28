"""
CSE 445 - Assignment #3, Problem #1 (d) and (e)
Tabular Q-learning in a 2x2 GridWorld.

Grid layout (exactly as drawn in the assignment):

        (0,1)   (1,1)  <- Goal (+1)
        (0,0)   (1,0)
        Start

Reading the drawing, the first index moves left -> right and the
second index moves bottom -> top. Therefore:
    UP    : (x, y) -> (x, y+1)
    DOWN  : (x, y) -> (x, y-1)
    RIGHT : (x, y) -> (x+1, y)
    LEFT  : (x, y) -> (x-1, y)
A move that would leave the grid keeps the agent where it is.

Reward : +1 when the agent ENTERS the goal (1,1), 0 otherwise.
Episode ends as soon as the goal is reached. gamma = 0.9.
Hyperparameters: alpha = 0.1, decaying epsilon (1.0 -> 0.1), 500 episodes.
A fixed epsilon = 0.1 was tried first: state (1,0) was then almost never
visited, so its Q-values did not converge. Decaying epsilon fixes this.
"""

import random
import numpy as np

# ------------------------------------------------------------------
# 1. Environment
# ------------------------------------------------------------------
STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]          # 4 states
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]           # 4 actions
MOVES = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
START, GOAL = (0, 0), (1, 1)
GRID_SIZE = 2

S_IDX = {s: i for i, s in enumerate(STATES)}        # state -> row of Q-table


def step(state, action):
    """Apply an action; return (next_state, reward, done)."""
    dx, dy = MOVES[action]
    nx, ny = state[0] + dx, state[1] + dy
    if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
        nx, ny = state                               # bump into wall -> stay
    next_state = (nx, ny)
    if next_state == GOAL:
        return next_state, 1.0, True
    return next_state, 0.0, False


# ------------------------------------------------------------------
# 2. Hyperparameters
# ------------------------------------------------------------------
ALPHA = 0.1          # learning rate
GAMMA = 0.9          # discount factor
EPS_START = 1.0      # epsilon at episode 1 (explore a lot)
EPS_MIN = 0.1        # final epsilon
EPS_DECAY = 0.99     # multiplied every episode
epsilon = EPS_START
EPISODES = 500
MAX_STEPS = 100      # safety cap per episode
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

# Q-table: 4 states x 4 actions, initialised with zeros (requirement 1)
Q = np.zeros((len(STATES), len(ACTIONS)))


def epsilon_greedy(state):
    """Requirement 2: epsilon-greedy action selection (random tie-break)."""
    if random.random() < epsilon:
        return random.randrange(len(ACTIONS))
    q = Q[S_IDX[state]]
    best = np.flatnonzero(q == q.max())
    return int(random.choice(best))


# ------------------------------------------------------------------
# 3. Training loop (requirement 3)
# ------------------------------------------------------------------
steps_per_episode, reward_per_episode = [], []

for ep in range(EPISODES):
    state, total_r = START, 0.0
    for t in range(1, MAX_STEPS + 1):
        a = epsilon_greedy(state)
        next_state, r, done = step(state, ACTIONS[a])

        # Bellman Q-learning update
        s, s2 = S_IDX[state], S_IDX[next_state]
        target = r if done else r + GAMMA * Q[s2].max()   # terminal: no future value
        Q[s, a] += ALPHA * (target - Q[s, a])

        total_r += r
        state = next_state
        if done:
            break
    epsilon = max(EPS_MIN, epsilon * EPS_DECAY)   # decay after each episode
    steps_per_episode.append(t)
    reward_per_episode.append(total_r)


# ------------------------------------------------------------------
# 4. Results (requirement 4 and part e)
# ------------------------------------------------------------------
def print_q_table(table, title):
    print(f"\n{title}")
    print(f"{'State':<8}" + "".join(f"{a:>9}" for a in ACTIONS))
    for st in STATES:
        tag = "  (goal, terminal)" if st == GOAL else ""
        row = "".join(f"{v:9.4f}" for v in table[S_IDX[st]])
        print(f"{str(st):<8}{row}{tag}")


print("=" * 60)
print("Q-learning on 2x2 GridWorld")
print(f"alpha={ALPHA}, gamma={GAMMA}, epsilon={EPS_START}->{EPS_MIN} (decay {EPS_DECAY}), "
      f"episodes={EPISODES}, seed={SEED}")
print("=" * 60)

print("\nTraining progress (average steps to reach goal):")
for lo in range(0, EPISODES, 100):
    chunk = steps_per_episode[lo:lo + 100]
    print(f"  Episodes {lo + 1:>3}-{lo + 100:<3}: avg steps = {np.mean(chunk):.2f}, "
          f"avg reward = {np.mean(reward_per_episode[lo:lo + 100]):.2f}")

print_q_table(Q, "Final learned Q-table:")

# Optimal policy extraction (part e)
print("\nOptimal policy pi*(s) = argmax_a Q(s,a):")
for st in STATES:
    if st == GOAL:
        continue
    q = Q[S_IDX[st]]
    best = [ACTIONS[i] for i in np.flatnonzero(np.isclose(q, q.max(), atol=1e-3))]
    print(f"  pi*{st} = {' / '.join(best)}   (max Q = {q.max():.4f})")

# Theoretical Q* by value iteration, to verify the gamma^k pattern
Q_star = np.zeros_like(Q)
for _ in range(200):
    for st in STATES:
        if st == GOAL:
            continue
        for ai, act in enumerate(ACTIONS):
            ns, r, done = step(st, act)
            Q_star[S_IDX[st], ai] = r if done else r + GAMMA * Q_star[S_IDX[ns]].max()

print_q_table(Q_star, "Theoretical optimal Q* (value iteration):")

print("\nCheck of greedy action values against gamma^k "
      "(k = number of steps after the first one):")
theory = {(0, 1): (1, GAMMA ** 0), (1, 0): (1, GAMMA ** 0), (0, 0): (2, GAMMA ** 1)}
for st, (n_steps, val) in theory.items():
    learned = Q[S_IDX[st]].max()
    print(f"  {st}: {n_steps} step(s) to goal -> theory {val:.4f}, "
          f"learned {learned:.4f}, error {abs(val - learned):.4f}")

# Optional plot of learning curve
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    window = 20
    smooth = np.convolve(steps_per_episode, np.ones(window) / window, mode="valid")
    plt.figure(figsize=(8, 4))
    plt.plot(steps_per_episode, alpha=0.3, label="steps per episode")
    plt.plot(range(window - 1, EPISODES), smooth, label=f"{window}-episode moving average")
    plt.axhline(2, color="k", ls="--", lw=1, label="optimal (2 steps)")
    plt.xlabel("Episode")
    plt.ylabel("Steps to reach goal")
    plt.title("Q-learning on 2x2 GridWorld")
    plt.legend()
    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=150)
    print("\nSaved learning curve to learning_curve.png")
except ImportError:
    pass
