import numpy as np

class DummyAgent:
    def __init__(self, env):
        self.env = env
        self.right_action = np.array([0.1, 0.12/2, 0.2, 0.05], dtype=np.float32)
        self.left_action = np.array([0.1, -0.12/2, 0.2, 0.05], dtype=np.float32)
    
    def get_action(self, leg):
        if leg == 'right':
            return self.right_action
        else:
            return self.left_action