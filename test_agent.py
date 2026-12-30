
from environment.grid_world import GridWorld
from agent.q_learning import QLearningAgent
import numpy as np

# Create environment
env = GridWorld()

# Create agent
agent = QLearningAgent(env.rows, env.cols)

# Load trained Q-table
agent.q_table = np.load("outputs/q_table.npy")

# Disable random exploration during testing
agent.epsilon = 0

# Reset environment
state = env.reset()

path = [state]
total_reward = 0

print("Trained Agent Navigation")
print("------------------------")

env.display()

# Let the trained agent navigate
for step in range(30):

    action = agent.choose_action(state)

    next_state, reward, done = env.step(action)

    state = next_state
    path.append(state)

    total_reward += reward

    print(f"\nStep {step + 1}")
    print("Position:", state)
    print("Reward:", reward)

    env.display()

    if done:
        print("\nGoal Reached!")
        break

else:
    print("\nAgent could not reach the goal.")

print("\nLearned Path:")
print(path)

print("Total Reward:", total_reward)
