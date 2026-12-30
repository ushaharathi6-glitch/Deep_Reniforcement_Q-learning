
from grid_world import GridWorld

env = GridWorld()

print("Initial Environment:")
env.display()

print("\nMoving Right:")

state, reward, done = env.step(3)

print("New Position:", state)
print("Reward:", reward)
print("Game Finished:", done)

env.display()
