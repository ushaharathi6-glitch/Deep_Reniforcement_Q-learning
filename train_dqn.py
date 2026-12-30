
from environment.grid_world import GridWorld
from agent.dqn_agent import DQNAgent

import numpy as np
import torch
import os


# Create environment
env = GridWorld()


# Convert environment state into neural network input
def encode_state(state):

    row, col, visited_mask = state

    features = [
        row / (env.rows - 1),
        col / (env.cols - 1)
    ]

    # Add visited-cell information
    for i in range(env.total_cells):

        visited = (visited_mask >> i) & 1

        features.append(visited)

    return np.array(features, dtype=np.float32)


# Neural network settings
state_size = 2 + env.total_cells
action_size = 4

agent = DQNAgent(state_size, action_size)


# Training settings
episodes = 500
max_steps = 100

rewards_per_episode = []
successful_episodes = 0

print("SMARTPATH AI - DEEP Q-LEARNING TRAINING")
print("---------------------------------------")

print("State size:", state_size)
print("Action size:", action_size)
print("Episodes:", episodes)


# Training loop
for episode in range(episodes):

    raw_state = env.reset()

    state = encode_state(raw_state)

    total_reward = 0

    for step in range(max_steps):

        # Select action using DQN
        action = agent.choose_action(state)

        # Perform action in environment
        next_raw_state, reward, done = env.step(action)

        next_state = encode_state(next_raw_state)

        # Store experience
        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        # Train neural network
        agent.train()

        state = next_state

        total_reward += reward

        if done:

            successful_episodes += 1
            break

    # Reduce exploration
    agent.reduce_epsilon()

    # Update target network every 10 episodes
    if (episode + 1) % 10 == 0:

        agent.update_target_network()

    rewards_per_episode.append(total_reward)

    # Display progress
    if (episode + 1) % 100 == 0:

        recent_average = np.mean(
            rewards_per_episode[-100:]
        )

        print(
            f"Episode: {episode + 1} | "
            f"Average Reward: {recent_average:.2f} | "
            f"Successes: {successful_episodes} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )


# Save trained model and rewards
os.makedirs("outputs", exist_ok=True)

torch.save(
    agent.model.state_dict(),
    "outputs/dqn_grid_model.pth"
)

np.save(
    "outputs/dqn_rewards.npy",
    np.array(rewards_per_episode)
)

print("\nDQN TRAINING COMPLETED!")

print("Successful Episodes:", successful_episodes)

print("Final Exploration Rate:", agent.epsilon)

print("Model saved: outputs/dqn_grid_model.pth")

print("Rewards saved: outputs/dqn_rewards.npy")
