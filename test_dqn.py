
from environment.grid_world import GridWorld
from agent.dqn_agent import DQNAgent

import numpy as np
import torch


# Create environment
env = GridWorld()

# State encoding
def encode_state(state):

    row, col, visited_mask = state

    features = [
        row / (env.rows - 1),
        col / (env.cols - 1)
    ]

    for i in range(env.total_cells):
        visited = (visited_mask >> i) & 1
        features.append(visited)

    return np.array(features, dtype=np.float32)


# Create agent
agent = DQNAgent(
    state_size=2 + env.total_cells,
    action_size=4
)

# Load trained model
agent.model.load_state_dict(
    torch.load(
        "outputs/dqn_grid_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

# Disable exploration
agent.epsilon = 0

print("SMARTPATH AI - DQN MODEL TEST")
print("--------------------------------")

# Test 100 episodes
test_episodes = 100
successful = 0
total_rewards = []
total_steps = []

for episode in range(test_episodes):

    state = encode_state(env.reset())

    total_reward = 0
    path = [env.position]

    for step in range(100):

        # Greedy action: use learned Q-values
        action = agent.choose_action(state)

        next_raw_state, reward, done = env.step(action)

        state = encode_state(next_raw_state)

        total_reward += reward
        path.append(env.position)

        if done:
            successful += 1
            break

    total_rewards.append(total_reward)
    total_steps.append(step + 1)


print("\nTEST RESULTS")
print("--------------------------------")

print("Total Episodes:", test_episodes)
print("Successful Episodes:", successful)

print(
    "Success Rate:",
    f"{successful / test_episodes * 100:.2f}%"
)

print(
    "Average Reward:",
    f"{np.mean(total_rewards):.2f}"
)

print(
    "Average Steps:",
    f"{np.mean(total_steps):.2f}"
)

# Display the final episode's grid
print("\nFINAL TEST GRID")
env.display()
