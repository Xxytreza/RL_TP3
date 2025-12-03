#set page(margin: 1in)
#set text(font: "Linux Libertine", size: 11pt)
#set par(justify: true, leading: 0.65em)

#align(center)[
  #text(size: 16pt, weight: "bold")[
    Deep Q-Learning on Atari Breakout
  ]
  
  #v(0.5em)
  
  Reinforcement Learning Project Report
  
  #v(0.3em)
  
  December 2025
]

#v(1em)

= Introduction

For this project, I had to choose between implementing a Deep Q-Network agent for either Pong or Breakout. I chose Breakout because I thought the challenge of hitting bricks and creating tunnels would be more interesting than just bouncing a ball back and forth. The goal was to recreate the approach from the famous DeepMind paper "Playing Atari with Deep Reinforcement Learning" by Mnih et al., which showed that deep neural networks could learn to play Atari games directly from pixel input.

The implementation follows the core ideas from the original paper, but I also added some of my own modifications to see if I could improve the learning. The article served as my main reference, especially for the network architecture and the experience replay mechanism, but I took some liberties with reward shaping using Gymnasium wrappers.

= Project Structure

The project is organized into several Python files in the `breakout/` directory, each handling a specific aspect of the implementation. The `dqn_network.py` file contains the neural network architecture, which I designed following the specifications in the DeepMind paper. They suggested using three convolutional layers followed by fully connected layers, so I implemented exactly that. The first layer uses 16 filters of size 8×8 with stride 4, the second uses 32 filters of 4×4 with stride 2, and then there's a fully connected layer with 256 units. This matches what they described in Section 4.1 of their paper, where they explain that this architecture can effectively process the 84×84 grayscale frames.

The `dqn_agent.py` file implements the actual DQN algorithm with experience replay. Following Algorithm 1 from the paper, I created a replay buffer that stores transitions and samples them randomly during training. The paper emphasized that this random sampling breaks the correlation between consecutive frames, which prevents the network from overfitting to recent experiences. I also implemented the epsilon-greedy exploration strategy they used, starting at 1.0 and decaying down to 0.1 over a million steps.

In `environment.py`, I set up the Breakout environment with all the preprocessing steps. The paper preprocesses frames by converting them to grayscale and resizing to 84×84, stacking 4 frames together to give the network a sense of motion. I did this using custom Gymnasium wrappers. But here's where I deviated from the paper: I added several custom wrappers that aren't in the original implementation. There's a `PaddleMovementPenaltyWrapper` that penalizes the agent for staying idle too long, because I noticed early on that the agent would just sit in one spot. I also created a `ConsecutiveBrickRewardWrapper` that gives bonus rewards for hitting multiple bricks in quick succession, encouraging the agent to create tunnels through the brick wall. There's also an `EdgeBrickRewardWrapper` that multiplies rewards when hitting bricks from the sides, since tunneling from the edges is a known good strategy in Breakout. Finally, I added a `LifeLossPenaltyWrapper` that gives a negative reward when the agent loses a life, making the survival signal more explicit.

One interesting challenge I ran into was with ball respawning. After losing a life, the ball would come back so quickly that the agent didn't have time to reposition the paddle. I solved this by adding a 15-frame delay with NOOP actions before firing the ball again. But this created another problem: the movement penalty wrapper would punish the agent during these forced NOOP frames. So I had to add a flag in the info dictionary to tell the penalty wrapper to ignore frames during respawn sequences.

The `train.py` file orchestrates the training loop, and `analyze.py` contains utilities for plotting training progress and evaluating checkpoints. I set it up to save checkpoints every 100 episodes and generate plots every 1000 episodes, which helped me monitor the learning progress without slowing things down too much.

= Results and Analysis

I trained several versions of the agent with different combinations of wrappers to see how each modification affected learning. The training ran for around 6000 episodes, which took quite a while even on a GPU.

#figure(
  image("plots/training_rewards_raw_all_true.png", width: 95%),
  caption: [Raw episode rewards during training with all wrappers enabled]
)

Looking at the raw rewards plot, you can see the typical noisy learning curve of reinforcement learning. The agent starts out getting almost no reward, then gradually improves as it learns to hit the ball. There are still plenty of bad episodes even after thousands of training steps, which is normal for this kind of stochastic environment.

#figure(
  image("plots/training_rewards_avg_all_true.png", width: 95%),
  caption: [100-episode moving average of rewards]
)

The moving average plot tells a clearer story. The agent went from averaging around 1 point per episode to consistently getting 6-8 points, with some peaks reaching above 10. This shows that the learning is actually working, even if individual episodes are still quite variable. The improvement is steady but not dramatic, which makes sense given how hard Breakout is to master.

#figure(
  image("plots/training_losses.png", width: 95%),
  caption: [Training loss over episodes]
)

The loss curve shows the Huber loss decreasing over time, which indicates the Q-network is getting better at predicting future rewards. After the initial warmup period, the loss stabilizes around 0.1 to 0.2, which is reasonable for this type of problem.

I also compared the performance with and without the edge brick bonus wrapper to see if encouraging side tunneling actually helped:

#figure(
  image("plots/checkpoint_evaluation_with_edge.png", width: 95%),
  caption: [Checkpoint evaluation with edge brick bonus enabled]
)

#figure(
  image("plots/checkpoint_evaluation_no_edge.png", width: 95%),
  caption: [Checkpoint evaluation without edge brick bonus]
)

Interestingly, the version without the edge bonus seems to have more consistent performance in the later checkpoints, though both versions show improvement over time. The edge bonus version has more variance, which suggests it might be learning a riskier but potentially higher-reward strategy. The moving average in red helps smooth out the noise and shows the overall trend.

= Conclusion

This project was a good exercise in implementing a classic deep reinforcement learning algorithm from scratch. Following the DeepMind paper gave me a solid foundation, but I learned a lot from experimenting with my own modifications. Some of them helped (like the life loss penalty), while others (like the edge brick bonus) had more mixed results.

The biggest challenges were debugging the environment wrappers and dealing with the slow training times. Getting the ball respawn timing right took several iterations, and I had to be careful about how the different wrappers interacted with each other. The experience replay mechanism from the paper definitely helped stabilize learning compared to standard Q-learning.

If I were to continue this project, I would train for much longer (the original paper used 50 million frames) and experiment with prioritized experience replay, which the paper mentions but doesn't implement. I might also try using dueling network architectures or double DQN, which are improvements that came after the original paper. Overall though, seeing the agent gradually learn to play Breakout from just pixels and rewards was pretty satisfying.

= Testing the Trained Agent

If you want to see the agent in action, I've included several ways to test the trained checkpoints. The simplest is to use the `evaluate.py` script, which loads a checkpoint and runs evaluation episodes. You can do this by running:

```bash
python breakout/evaluate.py checkpoints/penalty_true_combo_true_life_true_edge_true/dqn_breakout_final.pth
```

This will load the final checkpoint and run 10 evaluation episodes, printing the reward for each one. If you want to actually watch the agent play, you can add the `--render` flag to see it in real-time, or let it record videos by default (which it does automatically).

I've also included two recorded videos in the `videos_breakout_dqn/` directory showing the agent's performance. One video shows the agent trained without the edge brick bonus wrapper, and the other shows it with the edge bonus enabled. Comparing these videos side by side is interesting because you can see how the different reward shaping strategies influence the agent's playing style. The edge-bonus version tends to go for side tunnels more aggressively, while the version without it plays more conservatively.

For a more comprehensive analysis, you can use the `analyze.py` script to evaluate all checkpoints in a directory at once:

```bash
python breakout/analyze.py --evaluate_checkpoints --checkpoint_dir checkpoints/penalty_true_combo_true_life_true_edge_true/
```

This will load each checkpoint, run evaluation episodes on each one, and generate a plot showing how performance improved over the course of training. It's a good way to see whether the agent was still improving or had plateaued by the end of training.
