from collections import deque
import random

class InitialStateBuffer:
    def __init__(self, capacity=2000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state_snapshot):
        self.buffer.append(state_snapshot)

    def sample(self):
        return random.choice(self.buffer)

    def __len__(self):
        return len(self.buffer)