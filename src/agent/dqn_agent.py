# src/agent/dqn_agent.py

import numpy as np
import random
from collections import deque
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        
        # --- Hyperparameters (TUNED FOR ACCURACY/STABILITY/SPEED) ---
        self.memory = deque(maxlen=50000)   
        self.gamma = 0.999                  
        self.epsilon = 1.0   
        self.epsilon_min = 0.01 
        self.epsilon_decay = 0.9999         
        self.learning_rate = 0.0001         
        self.batch_size = 256               
        self.tau = 0.001                    

        # --- Neural Networks ---
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.target_model.set_weights(self.model.get_weights())

    def _build_model(self):
        """Creates a deeper Neural Network for complex physics."""
        model = Sequential()
        model.add(Dense(256, activation='relu', input_shape=(self.state_size,)))
        model.add(Dense(256, activation='relu')) 
        model.add(Dense(128, activation='relu')) 
        model.add(Dense(self.action_size, activation='linear'))
        model.compile(loss='mse', optimizer=Adam(learning_rate=self.learning_rate))
        return model

    def act(self, state):
        """Chooses an action based on epsilon-greedy policy."""
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state = np.expand_dims(state, axis=0)
        act_values = self.model.predict(state, verbose=0) 
        return np.argmax(act_values[0])

    def remember(self, state, action, reward, next_state, done):
        """Stores the experience tuple in the replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        """Trains the main network using a mini-batch of experiences."""
        if len(self.memory) < self.batch_size:
            return

        minibatch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*minibatch)
        
        states = np.array(states)
        next_states = np.array(next_states)
        
        current_q_values = self.model.predict(states, verbose=0)
        target_q_values_next = self.target_model.predict(next_states, verbose=0)
        
        targets = np.copy(current_q_values)
        
        for i in range(self.batch_size):
            if dones[i]:
                targets[i, actions[i]] = rewards[i]
            else:
                targets[i, actions[i]] = rewards[i] + self.gamma * np.amax(target_q_values_next[i])

        self.model.fit(states, targets, epochs=1, verbose=0)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def update_target_model(self):
        """Soft update for the target network weights."""
        weights = self.model.get_weights()
        target_weights = self.target_model.get_weights()
        
        for i in range(len(weights)):
            target_weights[i] = weights[i] * self.tau + target_weights[i] * (1 - self.tau)
        self.target_model.set_weights(target_weights)

    def save_model(self, path):
        """Saves the main network weights."""
        self.model.save(path)

    def load_model(self, path):
        """Loads the main network weights."""
        self.model = load_model(path)
        self.target_model.set_weights(self.model.get_weights())