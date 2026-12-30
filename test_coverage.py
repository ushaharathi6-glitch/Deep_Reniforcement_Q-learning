
from environment.grid_world import GridWorld

env = GridWorld()

print("Initial Grid:")
env.display()

print("\nMoving Right:")

state, reward, done = env.step(3)

print("State:", state[:2])
print("Reward:", reward)
print("Completed:", done)

env.display()
