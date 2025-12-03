import numpy as np
from gymnasium.wrappers import RecordVideo

from dqn_agent import DQNAgent
from environment import make_breakout_env


def evaluate_agent(agent: DQNAgent, n_episodes: int = 10, record_video: bool = True, render: bool = False, fast: bool = False):
    if fast:
        render_mode = None
        record_video = False
    else:
        render_mode = "human" if render else "rgb_array"
    env = make_breakout_env(render_mode=render_mode)
    
    if record_video and not render:
        env = RecordVideo(
            env,
            video_folder="videos_breakout_dqn",
            name_prefix="eval",
            episode_trigger=lambda x: True 
        )
    
    rewards = []
    
    print(f"\nEvaluating agent for {n_episodes} episodes...")
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        state = np.array(state)
        
        total_reward = 0.0
        done = False
        
        while not done:
            action = agent.get_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = np.array(next_state)
            done = terminated or truncated
            
            total_reward += reward
            state = next_state
        
        rewards.append(total_reward)
        print(f"Evaluation Episode {episode + 1}: Reward = {total_reward:.2f}")
    
    env.close()
    
    print(f"\nEvaluation Results:")
    print(f"  Mean reward: {np.mean(rewards):.2f}")
    print(f"  Std deviation: {np.std(rewards):.2f}")
    print(f"  Best episode: {np.max(rewards):.2f}")
    print(f"  Worst episode: {np.min(rewards):.2f}")
    
    return rewards


if __name__ == "__main__":
    import sys
    
    agent = DQNAgent(n_actions=4)
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = "checkpoints/dqn_breakout_final.pth"
    
    print(f"Loading model from {model_path}")
    agent.load(model_path)
    
    render = "--render" in sys.argv or "--watch" in sys.argv
    fast = "--fast" in sys.argv
    
    if fast:
        print("Running in fast mode (no rendering)...")
    
    evaluate_agent(agent, n_episodes=10, record_video=not render and not fast, render=render, fast=fast)
