"""
Day 7 -- ML Coding Exercise 1: Q-Learning on a Grid World (30 min)

Q-learning learns the optimal action-value function Q*(s,a) from
experience, without knowing the environment's transition model.

Update rule (after observing transition s, a, r, s'):
    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]

The grid world:
    - NxN grid, agent starts at (0,0), goal at (N-1, N-1)
    - Actions: 0=up, 1=right, 2=down, 3=left
    - Reward: +10 at goal, -1 per step (encourages shortest path)
    - Episode ends when goal is reached or max_steps exceeded
    - Walls: agent stays in place if action would move off-grid

Implement:
- GridWorld: simple environment with reset() and step(action)
- QLearningAgent: Q-table, epsilon-greedy action selection, learning

Run: python 01_q_learning.py
"""

import numpy as np


class GridWorld:
    def __init__(self, size=5):
        self.size = size
        self.goal = (size - 1, size - 1)
        self.state = None

    def reset(self):
        self.state = (0, 0)
        return self.state

    def step(self, action):
        r, c = self.state
        if action == 0:    # up
            r = max(0, r - 1)
        elif action == 1:  # right
            c = min(self.size - 1, c + 1)
        elif action == 2:  # down
            r = min(self.size - 1, r + 1)
        elif action == 3:  # left
            c = max(0, c - 1)

        self.state = (r, c)
        done = self.state == self.goal
        reward = 10.0 if done else -1.0
        return self.state, reward, done


class QLearningAgent:
    def __init__(self, n_states, n_actions, lr=0.1, gamma=0.99, epsilon=1.0,
                 epsilon_decay=0.995, epsilon_min=0.01):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.grid_size = int(np.sqrt(n_states))
        self.q_table = np.zeros((n_states, n_actions))

    def state_to_idx(self, state):
        return state[0] * self.grid_size + state[1]

    def select_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        idx = self.state_to_idx(state)
        return int(np.argmax(self.q_table[idx]))

    def update(self, state, action, reward, next_state, done):
        idx = self.state_to_idx(state)
        next_idx = self.state_to_idx(next_state)

        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_idx])

        self.q_table[idx, action] += self.lr * (target - self.q_table[idx, action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train(env, agent, n_episodes=1000, max_steps=100):
    rewards = []
    for _ in range(n_episodes):
        state = env.reset()
        total_reward = 0
        for _ in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if done:
                break
        agent.decay_epsilon()
        rewards.append(total_reward)
    return rewards


# --- Tests -------------------------------------------------------------------

def test_gridworld_reset():
    env = GridWorld(5)
    state = env.reset()
    assert state == (0, 0), f"Should start at (0,0), got {state}"


def test_gridworld_step():
    env = GridWorld(5)
    env.reset()
    s, r, done = env.step(1)
    assert s == (0, 1), f"Expected (0,1), got {s}"
    assert done == False


def test_gridworld_wall():
    env = GridWorld(5)
    env.reset()
    s, r, done = env.step(0)
    assert s == (0, 0), f"Should stay at (0,0) when hitting wall, got {s}"


def test_gridworld_goal():
    env = GridWorld(2)
    env.reset()
    env.step(1)
    s, r, done = env.step(2)
    assert s == (1, 1), f"Expected (1,1), got {s}"
    assert done == True
    assert r > 0, "Goal should give positive reward"


def test_agent_q_table_shape():
    agent = QLearningAgent(n_states=25, n_actions=4)
    assert agent.q_table.shape == (25, 4), f"Expected (25,4), got {agent.q_table.shape}"


def test_agent_select_action():
    agent = QLearningAgent(n_states=25, n_actions=4, epsilon=0.0)
    idx = agent.state_to_idx((0, 0))
    agent.q_table[idx, 1] = 10.0
    action = agent.select_action((0, 0))
    assert action == 1, f"With epsilon=0, should pick best action (1), got {action}"


def test_agent_exploration():
    agent = QLearningAgent(n_states=25, n_actions=4, epsilon=1.0)
    np.random.seed(42)
    counts = np.zeros(4)
    for _ in range(1000):
        a = agent.select_action((0, 0))
        counts[a] += 1
    assert all(c > 150 for c in counts), f"Actions not uniform enough: {counts}"


def test_training_improves():
    np.random.seed(42)
    env = GridWorld(4)
    agent = QLearningAgent(n_states=16, n_actions=4, lr=0.1, gamma=0.99,
                           epsilon=1.0, epsilon_decay=0.99, epsilon_min=0.01)
    rewards = train(env, agent, n_episodes=500, max_steps=100)
    early = np.mean(rewards[:50])
    late = np.mean(rewards[-50:])
    assert late > early, f"Agent should improve: early={early:.1f}, late={late:.1f}"


def test_optimal_policy():
    np.random.seed(42)
    env = GridWorld(3)
    agent = QLearningAgent(n_states=9, n_actions=4, lr=0.1, gamma=0.99,
                           epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01)
    train(env, agent, n_episodes=2000, max_steps=50)

    agent.epsilon = 0.0
    state = env.reset()
    path = [state]
    for _ in range(20):
        action = agent.select_action(state)
        state, _, done = env.step(action)
        path.append(state)
        if done:
            break
    assert path[-1] == (2, 2), f"Should reach goal, path ended at {path[-1]}"
    assert len(path) <= 7, f"Path too long ({len(path)}): {path}"


if __name__ == "__main__":
    tests = [test_gridworld_reset, test_gridworld_step, test_gridworld_wall,
             test_gridworld_goal, test_agent_q_table_shape,
             test_agent_select_action, test_agent_exploration,
             test_training_improves, test_optimal_policy]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")
