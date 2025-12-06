# train.py

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add the 'src' directory to the path to import local modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import the core components
from src.env.hcr_env import HCREnv
from src.agent.dqn_agent import DQNAgent

# --- Training Configuration (SET FOR 5000 EPISODES) ---
EPISODES = 5000  
TARGET_UPDATE_FREQ = 100 
SAVE_MODEL_FREQ = 100 

def main():
    # --- Initialization ---
    env = HCREnv() 
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size)
    
    # --- Logging Arrays ---
    all_rewards = []
    all_distances = []
    
    # --- Training Loop Start ---
    print("Starting DRL Training...")
    
    global_step = 0
    
    for e in range(1, EPISODES + 1):
        state, _ = env.reset() 
        done = False
        episode_reward = 0
        
        max_steps = 5000
        step_count = 0 
        
        while not done and step_count < max_steps:
            action = agent.act(state)
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.remember(state, action, reward, next_state, done)
            
            agent.replay()
            
            global_step += 1
            if global_step % TARGET_UPDATE_FREQ == 0:
                agent.update_target_model()
            
            state = next_state
            episode_reward += reward
            step_count += 1
            
            # Rendering only every 500 episodes to maximize training speed
            if e % 500 == 0:
                 env.render()

        # --- End of Episode ---
        final_distance = env.max_distance
        all_rewards.append(episode_reward)
        all_distances.append(final_distance)
        
        print(f"Episode: {e}/{EPISODES} | Reward: {episode_reward:.2f} | Distance: {final_distance:.2f} m | Epsilon: {agent.epsilon:.4f}")
        
        if e % SAVE_MODEL_FREQ == 0:
            agent.save_model(f"models/hcr_agent_ep{e}.h5")
            print(f"Model saved at episode {e}")

    # --- End of Training ---
    env.close()
    
    _plot_results(all_rewards, all_distances)
    
def _plot_results(rewards, distances):
    """Generates the required plots for visualization."""
    
    def moving_average(data, window_size):
        return np.convolve(data, np.ones(window_size), 'valid') / window_size
    
    window = 50
    avg_rewards = moving_average(rewards, window)
    avg_distances = moving_average(distances, window)

    os.makedirs('plots', exist_ok=True)

    # --- Plot 1: Learning Curve (Rewards) ---
    plt.figure(figsize=(12, 6))
    plt.plot(avg_rewards)
    plt.title('AI Learning Curve: Total Rewards per Episode')
    plt.xlabel(f'Episode (Smoothed by {window})')
    plt.ylabel('Average Total Reward')
    plt.grid(True)
    plt.savefig('plots/learning_curve.png')
    plt.close()

    # --- Plot 2: AI Performance (Distance) ---
    plt.figure(figsize=(12, 6))
    plt.plot(avg_distances)
    plt.title('AI Performance: Max Distance Traveled')
    plt.xlabel(f'Episode (Smoothed by {window})')
    plt.ylabel('Max Distance (m)')
    plt.grid(True)
    plt.savefig('plots/distance_performance.png')
    plt.close()

    print("\nVisualizations saved to the 'plots/' directory.")

if __name__ == "__main__":
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    
    main()