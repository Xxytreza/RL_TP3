import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing
import numpy as np
import ale_py
from collections import deque


class FireResetWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        assert env.unwrapped.get_action_meanings()[1] == 'FIRE'
        self.lives = 0
        self.was_real_done = True
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # we "FIRE" to start the game
        obs, _, _, _, info = self.env.step(1)
        self.lives = self.env.unwrapped.ale.lives()
        self.was_real_done = False
        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        lives = self.env.unwrapped.ale.lives()
        
        if lives < self.lives and lives > 0 and not terminated:

            for _ in range(3):
                obs, _, _, _, info = self.env.step(1)  # FIRE
        
        self.lives = lives
        return obs, reward, terminated, truncated, info


class FrameStackWrapper(gym.Wrapper):
    def __init__(self, env, num_stack=4):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = deque(maxlen=num_stack)
        
        low = env.observation_space.low
        high = env.observation_space.high
        
        self.observation_space = gym.spaces.Box(
            low=np.repeat(low[np.newaxis, ...], num_stack, axis=0),
            high=np.repeat(high[np.newaxis, ...], num_stack, axis=0),
            dtype=env.observation_space.dtype
        )
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.num_stack):
            self.frames.append(obs.copy())
        return self._get_observation(), info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs.copy())
        return self._get_observation(), reward, terminated, truncated, info
    
    def _get_observation(self):
        assert len(self.frames) == self.num_stack, f"Expected {self.num_stack} frames, got {len(self.frames)}"
        return np.stack(list(self.frames), axis=0).astype(np.float32)


class PaddleMovementPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=-0.01, idle_steps_threshold=10):
        super().__init__(env)
        self.penalty = penalty
        self.idle_steps_threshold = idle_steps_threshold
        self.idle_steps = 0
        self.last_action = None
        self.movement_actions = {2, 3}
    
    def reset(self, **kwargs):
        self.idle_steps = 0
        self.last_action = None
        return self.env.reset(**kwargs)
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        if action not in self.movement_actions:
            self.idle_steps += 1
        else:
            self.idle_steps = 0
        
        if self.idle_steps >= self.idle_steps_threshold:
            reward += self.penalty
        
        self.last_action = action
        return obs, reward, terminated, truncated, info


class ConsecutiveBrickRewardWrapper(gym.Wrapper):
    def __init__(self, env, time_threshold=20, bonus_multiplier=2.0):
        super().__init__(env)
        self.time_threshold = time_threshold
        self.bonus_multiplier = bonus_multiplier
        self.steps_since_last_hit = 0
        self.combo_count = 0
    
    def reset(self, **kwargs):
        self.steps_since_last_hit = 0
        self.combo_count = 0
        return self.env.reset(**kwargs)
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.steps_since_last_hit += 1
        
        if reward > 0:
            if self.steps_since_last_hit < self.time_threshold:
                self.combo_count += 1
                reward += reward * self.bonus_multiplier * self.combo_count
            else:
                self.combo_count = 0
            
            self.steps_since_last_hit = 0
        
        if terminated or truncated:
            self.combo_count = 0
            self.steps_since_last_hit = 0
            
        return obs, reward, terminated, truncated, info


class LifeLossPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=-1.0):
        super().__init__(env)
        self.penalty = penalty
        self.lives = 0
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        lives = self.env.unwrapped.ale.lives()
        
        if lives < self.lives and lives > 0:
            reward += self.penalty
            
        self.lives = lives
        return obs, reward, terminated, truncated, info


class EdgeBrickRewardWrapper(gym.Wrapper):
    def __init__(self, env, edge_multiplier=2.0, edge_threshold=0.25):
        super().__init__(env)
        self.edge_multiplier = edge_multiplier
        self.edge_threshold = edge_threshold
        self.last_ram = None
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_ram = self.env.unwrapped.ale.getRAM().copy()
        return obs, info
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        if reward > 0:
            # get ball x position from RAM
            # RAM address 99 contains ball x position (0-159)
            ram = self.env.unwrapped.ale.getRAM()
            ball_x = ram[99]
            
            # screen width is 160 pixels
            # edge threshold: leftmost 25% or rightmost 25%
            screen_width = 160
            left_edge = screen_width * self.edge_threshold
            right_edge = screen_width * (1 - self.edge_threshold)
            
            # give bonus if touches far left or far right
            if ball_x < left_edge or ball_x > right_edge:
                reward *= self.edge_multiplier
                
        return obs, reward, terminated, truncated, info


def make_breakout_env(render_mode=None, use_movement_penalty=False, use_combo_reward=False, use_life_loss_penalty=False, use_edge_brick_bonus=False):
    env = gym.make("ALE/Breakout-v5", render_mode=render_mode, frameskip=1)
    
    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        grayscale_newaxis=False,
        scale_obs=True
    )
    
    env = FrameStackWrapper(env, num_stack=4)
    
    env = FireResetWrapper(env)
    
    if use_movement_penalty:
        env = PaddleMovementPenaltyWrapper(env, penalty=-0.05, idle_steps_threshold=10)
        
    if use_combo_reward:
        env = ConsecutiveBrickRewardWrapper(env, time_threshold=20, bonus_multiplier=2.0)

    if use_life_loss_penalty:
        env = LifeLossPenaltyWrapper(env, penalty=-1.0)
        
    if use_edge_brick_bonus:
        env = EdgeBrickRewardWrapper(env, edge_multiplier=2.5, edge_threshold=0.25)
    
    return env
