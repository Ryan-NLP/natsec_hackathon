import numpy as np
from .config import WORLD_SIZE, DT
class TargetSimulator:
    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed); self.t = 0
        self.state = np.array([15.0,20.0,1.1,0.65])
    def step(self):
        x,y,vx,vy = self.state
        ax, ay = (0.12, -0.09) if 35 <= self.t <= 65 else (0.0,0.0)
        vx = vx + ax*DT + self.rng.normal(0,0.02); vy = vy + ay*DT + self.rng.normal(0,0.02)
        x = x + vx*DT; y = y + vy*DT
        if x < 5 or x > WORLD_SIZE-5: vx *= -1
        if y < 5 or y > WORLD_SIZE-5: vy *= -1
        x = np.clip(x,5,WORLD_SIZE-5); y = np.clip(y,5,WORLD_SIZE-5)
        self.state = np.array([x,y,vx,vy]); self.t += 1
        return self.state.copy()
