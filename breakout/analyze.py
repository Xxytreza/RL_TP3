import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import re
import sys
import argparse

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from dqn_agent import DQNAgent
from evaluate import evaluate_agent
from environment import make_breakout_env

def save_training_data(rewards, losses, filename="training_data.npz"):
    """Save training rewards and losses to a file."""
    np.savez(filename, rewards=rewards, losses=losses)
    print(f"Training data saved to {filename}")

def load_training_data(filename="training_data.npz"):
    """Load training rewards and losses from a file."""
    data = np.load(filename)
    return data['rewards'], data['losses']

def plot_training_results(rewards, losses, save_dir="plots"):
    """Plot training rewards and losses."""
    os.makedirs(save_dir, exist_ok=True)
    
    # plot Raw Rewards
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, label='Episode Reward', alpha=0.6, color='blue')
    plt.title('Training Rewards (Raw) over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'training_rewards_raw.png'))
    plt.close()

    # plot Moving Average Rewards
    window_size = 100
    if len(rewards) >= window_size:
        plt.figure(figsize=(12, 6))
        moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        plt.plot(range(window_size-1, len(rewards)), moving_avg, label=f'{window_size}-Episode Moving Avg', color='red', linewidth=2)
        plt.title(f'Training Rewards ({window_size}-Episode Moving Avg)')
        plt.xlabel('Episode')
        plt.ylabel('Average Reward')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, 'training_rewards_avg.png'))
        plt.close()
    
    # plot Losses
    plt.figure(figsize=(12, 6))
    plt.plot(losses, label='Episode Loss', color='orange', alpha=0.6)
    
    if len(losses) >= window_size:
        moving_avg_loss = np.convolve(losses, np.ones(window_size)/window_size, mode='valid')
        plt.plot(range(window_size-1, len(losses)), moving_avg_loss, label=f'{window_size}-Episode Moving Avg', color='red', linewidth=2)
        
    plt.title('Training Loss over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'training_losses.png'))
    plt.close()
    
    print(f"Plots saved to {save_dir}/")

def analyze_performance(rewards):
    """Print basic statistics about the training performance."""
    rewards = np.array(rewards)
    print("\nTraining Performance Analysis:")
    print(f"Total Episodes: {len(rewards)}")
    print(f"Average Reward: {np.mean(rewards):.2f}")
    print(f"Max Reward: {np.max(rewards):.2f}")
    print(f"Min Reward: {np.min(rewards):.2f}")
    
    if len(rewards) >= 100:
        recent = rewards[-100:]
        print(f"\nLast 100 Episodes:")
        print(f"Average Reward: {np.mean(recent):.2f}")
        print(f"Max Reward: {np.max(recent):.2f}")
        print(f"Std Dev: {np.std(recent):.2f}")

def evaluate_all_checkpoints(checkpoint_dir="checkpoints", n_eval_episodes=20, save_dir="plots"):
    """
    Load every checkpoint in the directory, evaluate it, and plot the results.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "*.pth"))
    
    checkpoints = []
    for cp in checkpoint_files:
        match = re.search(r"ep(\d+)", cp)
        if match:
            episode_num = int(match.group(1))
            checkpoints.append((episode_num, cp))
        elif "final" in cp:
            pass
    
    checkpoints.sort(key=lambda x: x[0])
    
    if not checkpoints:
        print("No numbered checkpoints found.")
        return

    print(f"Found {len(checkpoints)} checkpoints to evaluate.")
    
    env = make_breakout_env()
    n_actions = env.action_space.n
    env.close()
    
    agent = DQNAgent(n_actions=n_actions)
    
    eval_episodes = []
    eval_rewards = []
    eval_stds = []
    
    for episode_num, cp_path in checkpoints:
        print(f"\nEvaluating checkpoint: {cp_path} (Episode {episode_num})")
        try:
            agent.load(cp_path)
            rewards = evaluate_agent(agent, n_episodes=n_eval_episodes, record_video=False, render=False, fast=True)
            
            mean_reward = np.mean(rewards)
            std_reward = np.std(rewards)
            
            eval_episodes.append(episode_num)
            eval_rewards.append(mean_reward)
            eval_stds.append(std_reward)
            
            print(f"  -> Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
        except Exception as e:
            print(f"  -> Failed to load or evaluate: {e}")

    plt.figure(figsize=(12, 6))
    plt.errorbar(eval_episodes, eval_rewards, yerr=eval_stds, fmt='-o', capsize=5, label='Mean Evaluation Reward')
    
    window_size = 5
    if len(eval_rewards) >= window_size:
        moving_avg = np.convolve(eval_rewards, np.ones(window_size)/window_size, mode='valid')
        plt.plot(eval_episodes[window_size-1:], moving_avg, label=f'{window_size}-Point Moving Avg', color='red', linewidth=2)
        
    plt.title('Evaluation Performance across Checkpoints')
    plt.xlabel('Training Episode')
    plt.ylabel('Average Reward (5 episodes)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plot_path = os.path.join(save_dir, 'checkpoint_evaluation.png')
    plt.savefig(plot_path)
    plt.close()
    
    print(f"\nEvaluation plot saved to {plot_path}")
    
    np.savez(os.path.join(save_dir, "evaluation_data.npz"), episodes=eval_episodes, rewards=eval_rewards, stds=eval_stds)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate_checkpoints", action="store_true", help="Evaluate all checkpoints in checkpoints/ folder")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory containing checkpoints to evaluate")
    parser.add_argument("--data_file", type=str, default="training_data.npz", help="Path to training data file")
    args = parser.parse_args()

    if args.evaluate_checkpoints:
        evaluate_all_checkpoints(checkpoint_dir=args.checkpoint_dir)
    elif os.path.exists(args.data_file):
        rewards, losses = load_training_data(args.data_file)
        analyze_performance(rewards)
        plot_training_results(rewards, losses)
    else:
        print(f"No {args.data_file} found. Run training first or use --evaluate_checkpoints.")
