
import numpy as np
import random


class QLearningAgent:

    def __init__(self):

        # Learning parameters
        self.learning_rate = 0.1
        self.discount_factor = 0.9
        self.epsilon = 1.0

        # Dictionary to store Q-values
        self.q_table = {}

        # Four possible actions
        self.actions = [0, 1, 2, 3]

    def get_q_values(self, state):

        # Create Q-values for new states
        if state not in self.q_table:
            self.q_table[state] = np.zeros(4)

        return self.q_table[state]

    def choose_action(self, state):

        # Exploration
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        # Exploitation
        q_values = self.get_q_values(state)

        # Randomly select among equally good actions
        best_value = np.max(q_values)

        best_actions = [
            action
            for action in self.actions
            if q_values[action] == best_value
        ]

        return random.choice(best_actions)

    def learn(self, state, action, reward, next_state, done):

        current_q = self.get_q_values(state)[action]

        if done:
            target = reward

        else:
            next_q = self.get_q_values(next_state)

            target = reward + self.discount_factor * np.max(next_q)

        # Q-Learning update formula
        self.q_table[state][action] = (
            current_q +
            self.learning_rate * (target - current_q)
        )

    def reduce_epsilon(self):

        self.epsilon = max(
            0.05,
            self.epsilon * 0.9999
        )
