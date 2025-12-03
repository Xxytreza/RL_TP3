import os
import numpy as np
import gymnasium as gym

from dqn_agent import DQNAgent
from environment import make_breakout_env
from analyze import save_training_data, plot_training_results, analyze_performance


def play_and_train(env: gym.Env, agent: DQNAgent, warmup_steps: int = 10000, total_steps: int = 0) -> tuple[float, float, int]:
    state, _ = env.reset()

    total_reward = 0.0
    losses = []
    steps_in_episode = 0
    
    done = False
    while not done:
        action = agent.get_action(state, training=True)
        
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        agent.store_transition(state, action, reward, next_state, done)
        
        total_steps += 1
        steps_in_episode += 1
        
        if total_steps > warmup_steps:
            loss = agent.update()
            if loss is not None:
                losses.append(loss)
        
        total_reward += reward
        state = next_state
    
    avg_loss = np.mean(losses) if losses else 0.0
    return total_reward, avg_loss, total_steps


def train_dqn(
    n_episodes: int = 2000,
    warmup_steps: int = 10000,
    save_freq: int = 100,
    use_movement_penalty: bool = False,
    use_combo_reward: bool = False,
    use_life_loss_penalty: bool = False,
    use_edge_brick_bonus: bool = False,
    checkpoint_path: str = None,
    start_episode: int = 0,
):
    env = make_breakout_env(
        use_movement_penalty=use_movement_penalty, 
        use_combo_reward=use_combo_reward,
        use_life_loss_penalty=use_life_loss_penalty,
        use_edge_brick_bonus=use_edge_brick_bonus
    )
    agent = DQNAgent(
        n_actions=env.action_space.n,
        learning_rate=1e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_decay_steps=1_000_000, # as said in the article when steps=1M the epsilon should be at 0.1
        buffer_capacity=100_000,
        batch_size=32,
        target_update_freq=10_000,
    )
    
    if checkpoint_path:
        print(f"Loading checkpoint from {checkpoint_path}...")
        agent.load(checkpoint_path)
        print(f"Checkpoint loaded. Resuming from episode {start_episode}")
    
    checkpoint_dir = f"checkpoints/penalty_{str(use_movement_penalty).lower()}_combo_{str(use_combo_reward).lower()}_life_{str(use_life_loss_penalty).lower()}_edge_{str(use_edge_brick_bonus).lower()}"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    episode_rewards = []
    episode_losses = []
    total_steps = 0
    
    # load previous training data if resuming
    if checkpoint_path and os.path.exists("training_data.npz"):
        print("Loading previous training data...")
        prev_rewards, prev_losses = np.load("training_data.npz", allow_pickle=True)['rewards'], np.load("training_data.npz", allow_pickle=True)['losses']
        episode_rewards = list(prev_rewards[:start_episode])
        episode_losses = list(prev_losses[:start_episode])
        print(f"Loaded {len(episode_rewards)} previous episodes")
    
    print(f"Starting training for {n_episodes} episodes...")
    print(f"Warmup steps: {warmup_steps}")
    
    for episode in range(start_episode, n_episodes):
        reward, loss, total_steps = play_and_train(env, agent, warmup_steps, total_steps)
        episode_rewards.append(reward)
        episode_losses.append(loss)
        
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
            print(f"Episode {episode}/{n_episodes}, "
                  f"Reward: {reward:.2f}, "
                  f"Avg Reward (last 100): {avg_reward:.2f}, "
                  f"Epsilon: {agent.epsilon:.3f}, "
                  f"Loss: {loss:.4f}, "
                  f"Total Steps: {total_steps}, "
                  f"Updates: {agent.timestep}")
        
        if episode % save_freq == 0 and episode > 0:
            agent.save(f"{checkpoint_dir}/dqn_breakout_ep{episode}.pth")
            print(f"Model saved at episode {episode}")

        if episode % 1000 == 0 and episode > 0:
            save_training_data(episode_rewards, episode_losses)
            plot_training_results(episode_rewards, episode_losses)
            analyze_performance(episode_rewards)
    
    agent.save(f"{checkpoint_dir}/dqn_breakout_final.pth")
    print("Final model saved")
    
    save_training_data(episode_rewards, episode_losses)
    plot_training_results(episode_rewards, episode_losses)
    analyze_performance(episode_rewards)
    
    env.close()
    return agent, episode_rewards, episode_losses