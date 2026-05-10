import torch
import random
import numpy as np
import copy
from collections import deque
from model import DQN
import os

class Agent:
    def __init__(self):
        self.model = DQN()
        self.target_model = copy.deepcopy(self.model)  # 🎯 Target network for stable learning
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.memory = deque(maxlen=50000)  # much larger replay buffer

        self.gamma = 0.99  # higher discount = values future rewards more

        # exploration — aggressive decay for fast convergence
        self.epsilon = 1.0
        self.epsilon_decay = 0.92   # decays much faster for 20-50 episode target
        self.epsilon_min = 0.01     # keeps a tiny bit of exploration

        self.batch_size = 64  # smaller batches = faster updates

        # 🏆 best model tracking
        self.best_score = -float('inf')

        # 🔄 Load model if exists
        if os.path.exists("models/best_dqn_model.pth"):
            try:
                self.model.load_state_dict(torch.load("models/best_dqn_model.pth", weights_only=True))
                self.target_model.load_state_dict(self.model.state_dict())
                self.epsilon = 0.1  # if resuming, explore less
                print("✅ Best model loaded! Resuming training.")
            except:
                print("⚠️ Model file found but couldn't load. Starting fresh.")
        elif os.path.exists("models/dqn_model.pth"):
            try:
                self.model.load_state_dict(torch.load("models/dqn_model.pth", weights_only=True))
                self.target_model.load_state_dict(self.model.state_dict())
                self.epsilon = 0.1
                print("✅ Model loaded! Resuming training.")
            except:
                print("⚠️ Model file found but couldn't load. Starting fresh.")
        else:
            print("🆕 No saved model found. Training from scratch.")

    # 🎯 choose action
    def act(self, state, demo=False):
        if not demo and random.random() < self.epsilon:
            return random.randint(0, 3)  # 4 actions now

        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state)

        return torch.argmax(q_values).item()

    # 🧠 store experience
    def remember(self, s, a, r, ns, done):
        self.memory.append((s, a, r, ns, done))

    # 🔥 optimized training with target network + Huber loss + gradient clipping
    def train(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)

        states = torch.FloatTensor(np.array([b[0] for b in batch]))
        actions = torch.LongTensor(np.array([b[1] for b in batch]))
        rewards = torch.FloatTensor(np.array([b[2] for b in batch]))
        next_states = torch.FloatTensor(np.array([b[3] for b in batch]))
        dones = torch.FloatTensor(np.array([b[4] for b in batch]))

        # current Q values
        q_values = self.model(states)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # 🎯 next Q values from TARGET network (much more stable)
        with torch.no_grad():
            next_q_values = self.target_model(next_states)
            max_next_q_value = next_q_values.max(1)[0]

        # expected Q values
        expected_q_value = rewards + self.gamma * max_next_q_value * (1 - dones)

        # 📉 Huber loss — more robust than MSE for RL
        loss = torch.nn.functional.smooth_l1_loss(q_value, expected_q_value)

        # backprop with gradient clipping
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

    # 🔄 sync target network (call every N episodes)
    def update_target(self):
        self.target_model.load_state_dict(self.model.state_dict())
        print("🔄 Target network synced!")

    # 📉 decay epsilon (called once per episode)
    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # 🏆 save best model (call from main.py)
    def save_best(self, score):
        os.makedirs("models", exist_ok=True)
        if score > self.best_score:
            self.best_score = score
            torch.save(self.model.state_dict(), "models/best_dqn_model.pth")
            print(f"🏆 New best model saved! Score: {score:.1f}")
            return True
        return False

    # 💾 regular save
    def save(self):
        os.makedirs("models", exist_ok=True)
        torch.save(self.model.state_dict(), "models/dqn_model.pth")
        print("💾 Model checkpoint saved!")