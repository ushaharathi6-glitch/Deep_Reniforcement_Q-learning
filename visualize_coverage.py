
import os
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from environment.grid_world import GridWorld
from agent.q_learning import QLearningAgent


# --------------------------------
# 1. Load environment and Q-table
# --------------------------------

env = GridWorld()

agent = QLearningAgent()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "coverage_q_table.pkl")

agent.q_table = joblib.load(MODEL_PATH)
agent.epsilon = 0


# --------------------------------
# 2. Get the learned navigation path
# --------------------------------

state = env.reset()

path = [state[:2]]
total_reward = 0
max_steps = 200

for step in range(max_steps):

    action = agent.choose_action(state)

    next_state, reward, done = env.step(action)

    path.append(next_state[:2])

    total_reward += reward
    state = next_state

    if done:
        break


print("\nSMARTPATH AI - COVERAGE VISUALIZATION")
print("-------------------------------------")
visited_count = bin(state[2]).count("1")

print("Visited cells:", visited_count, "/", len(env.free_cells))
print("Total steps:", len(path) - 1)
print("Total reward:", total_reward)
print("Goal reached:", done)


# --------------------------------
# 3. Create the grid visualization
# --------------------------------

rows = env.rows
cols = env.cols

fig, ax = plt.subplots(figsize=(9, 9))

for row in range(rows):
    for col in range(cols):

        position = (row, col)

        # Obstacle cells
        if position in env.obstacles:
            color = "black"

        # Visited cells
        elif env.visited_mask & (1 << env.cell_ids[position]):
            color = "lightgreen"

        # Unvisited cells
        else:
            color = "white"

        rectangle = patches.Rectangle(
            (col, row),
            1,
            1,
            linewidth=1.5,
            edgecolor="black",
            facecolor=color,
            zorder=1
        )

        ax.add_patch(rectangle)


# --------------------------------
# 4. Draw ONE continuous path
# --------------------------------

# Convert grid positions into cell-center coordinates
x = [col + 0.5 for row, col in path]
y = [row + 0.5 for row, col in path]

# Draw the complete path using one plot command
ax.plot(
    x,
    y,
    color="blue",
    linewidth=2.5,
    marker="o",
    markersize=3,
    solid_capstyle="round",
    solid_joinstyle="round",
    zorder=5,
    label="Continuous Robot Path"
)


# --------------------------------
# 5. Mark Start and Goal
# --------------------------------

start_row, start_col = env.start
goal_row, goal_col = env.goal

ax.text(
    start_col + 0.5,
    start_row + 0.5,
    "START",
    ha="center",
    va="center",
    color="darkgreen",
    fontsize=8,
    fontweight="bold",
    zorder=6
)

ax.text(
    goal_col + 0.5,
    goal_row + 0.5,
    "GOAL",
    ha="center",
    va="center",
    color="red",
    fontsize=8,
    fontweight="bold",
    zorder=6
)


# --------------------------------
# 6. Configure the grid
# --------------------------------

ax.set_xlim(0, cols)
ax.set_ylim(0, rows)

ax.set_xticks(range(cols + 1))
ax.set_yticks(range(rows + 1))

ax.set_aspect("equal")
ax.invert_yaxis()

ax.set_title(
    "SmartPath AI - Complete Grid Coverage",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_xlabel("Columns")
ax.set_ylabel("Rows")

ax.legend(loc="upper left", bbox_to_anchor=(1, 1))

plt.tight_layout()


# --------------------------------
# 7. Save and display visualization
# --------------------------------

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "continuous_coverage_path.png"
)

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)

print("\nVisualization saved at:")
print(OUTPUT_PATH)

plt.show()
