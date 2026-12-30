
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# Use CPU for training
device = torch.device("cpu")


# 1. Neural Network
class DQNNetwork(nn.Module):

    def __init__(self, state_size, action_size):

        super(DQNNetwork, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_size)
        )

    def forward(self, state):

        return self.network(state)


# 2. Deep Q-Learning Agent
class DQNAgent:

    def __init__(self, state_size, action_size):

        self.state_size = state_size
        self.action_size = action_size

        # Learning parameters
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

        self.learning_rate = 0.001
        self.batch_size = 64

        # Experience replay memory
        self.memory = deque(maxlen=10000)

        # Main neural network
        self.model = DQNNetwork(
            state_size,
            action_size
        ).to(device)

        # Target neural network
        self.target_model = DQNNetwork(
            state_size,
            action_size
        ).to(device)

        self.update_target_network()

        # Optimizer and loss
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

        self.loss_function = nn.MSELoss()

    # 3. Convert state into neural network input
    def preprocess_state(self, state):

        return torch.tensor(
            state,
            dtype=torch.float32,
            device=device
        )

    # 4. Choose an action
    def choose_action(self, state):

        if random.random() < self.epsilon:

            return random.randrange(self.action_size)

        state_tensor = self.preprocess_state(state)

        with torch.no_grad():

            q_values = self.model(
                state_tensor.unsqueeze(0)
            )

        return torch.argmax(q_values).item()

    # 5. Store experience
    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    # 6. Train using replay memory
    def train(self):

        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states = torch.tensor(
            np.array([x[0] for x in batch]),
            dtype=torch.float32
        )

        actions = torch.tensor(
            [x[1] for x in batch],
            dtype=torch.int64
        )

        rewards = torch.tensor(
            [x[2] for x in batch],
            dtype=torch.float32
        )

        next_states = torch.tensor(
            np.array([x[3] for x in batch]),
            dtype=torch.float32
        )

        dones = torch.tensor(
            [x[4] for x in batch],
            dtype=torch.float32
        )

        # Current Q-values
        current_q = self.model(states)

        current_q = current_q.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # Target Q-values
        with torch.no_grad():

            next_q = self.target_model(
                next_states
            ).max(1)[0]

            target_q = (
                rewards +
                self.gamma * next_q * (1 - dones)
            )

        # Calculate loss
        loss = self.loss_function(
            current_q,
            target_q
        )

        # Update neural network
        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        return loss.item()

    # 7. Update target network
    def update_target_network(self):

        self.target_model.load_state_dict(
            self.model.state_dict()
        )

    # 8. Reduce exploration
    def reduce_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )
