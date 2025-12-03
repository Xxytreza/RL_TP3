from train import train_dqn
from evaluate import evaluate_agent


if __name__ == "__main__":
    # To resume from a checkpoint, specify checkpoint_path and start_episode
    # Example: 
    # checkpoint_path = "checkpoints/penalty_true_combo_true_life_true_edge_true/dqn_breakout_ep1000.pth"
    # agent, rewards, losses = train_dqn(n_episodes=200000, use_movement_penalty=True, use_combo_reward=True, use_life_loss_penalty=True, use_edge_brick_bonus=True, checkpoint_path=checkpoint_path, start_episode=1000)
    
    agent, rewards, losses = train_dqn(
    n_episodes=200000, 
    use_movement_penalty=True, 
    use_combo_reward=True, 
    use_life_loss_penalty=True, 
    use_edge_brick_bonus=False,
)
    
    eval_rewards = evaluate_agent(agent, n_episodes=5)
