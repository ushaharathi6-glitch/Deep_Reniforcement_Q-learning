
import joblib

from environment.grid_world import GridWorld
from agent.q_learning import QLearningAgent


# Create environment and agent
env = GridWorld()
agent = QLearningAgent()

# Load trained Q-table
agent.q_table = joblib.load(
    "outputs/coverage_q_table.pkl"
)

# Disable exploration
agent.epsilon = 0

# Start navigation
state = env.reset()

path = [env.position]
total_reward = 0

print("SMARTPATH AI - COVERAGE TEST")
print("-----------------------------")

# Navigate using the trained Q-table
for step in range(200):

    action = agent.choose_action(state)

    next_state, reward, done = env.step(action)

    state = next_state

    path.append(env.position)

    total_reward += reward

    if done:
        print("\nAll cells covered!")
        break

else:
    print("\nMaximum steps reached!")

# Display results
print("\nFinal Grid:")
env.display()

print("\nCoverage:", env.get_visited_count(), "/", env.total_cells)

print("Total Steps:", len(path) - 1)

print("Total Reward:", total_reward)

print("\nLearned Navigation Path:")
print(path)

if done and env.get_visited_count() == env.total_cells:
    print("\nSUCCESS: Complete grid coverage achieved!")
else:
    print("\nCoverage not completed. Further training required.")
