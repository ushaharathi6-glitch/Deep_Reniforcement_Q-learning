
from environment.grid_world import GridWorld
from agent.q_learning import QLearningAgent

import numpy as np
import os
import joblib


# Create environment
env = GridWorld()

# Create new Q-learning agent
agent = QLearningAgent()


# Training settings
episodes = 50000
max_steps = 100

rewards_per_episode = []

successful_episodes = 0
best_coverage = 0


print("Complete Grid Coverage Training Started!")
print("----------------------------------------")

for episode in range(episodes):

    state = env.reset()

    total_reward = 0

    for step in range(max_steps):

        # Choose action
        action = agent.choose_action(state)

        # Perform movement
        next_state, reward, done = env.step(action)

        # Learn from experience
        agent.learn(
            state,
            action,
            reward,
            next_state,
            done
        )

        state = next_state

        total_reward += reward

        if done:
            successful_episodes += 1
            break

    # Update exploration rate
    agent.reduce_epsilon()

    # Store episode reward
    rewards_per_episode.append(total_reward)

    # Track maximum coverage
    coverage = env.get_visited_count()

    best_coverage = max(best_coverage, coverage)

    if (episode + 1) % 5000 == 0:

        print(
            f"Episode: {episode + 1} | "
            f"Reward: {total_reward} | "
            f"Coverage: {coverage}/"
            f"{env.total_cells} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )


# Create output folder
os.makedirs("outputs", exist_ok=True)

# Save trained Q-table
joblib.dump(
    agent.q_table,
    "outputs/coverage_q_table.pkl"
)

# Save training rewards
np.save(
    "outputs/rewards_coverage.npy",
    np.array(rewards_per_episode)
)

print("\nTraining Completed!")

print("Successful Episodes:", successful_episodes)

print("Best Coverage:", best_coverage, "/", env.total_cells)

print("Total Learned States:", len(agent.q_table))

print("\nCoverage Q-table saved successfully!")
