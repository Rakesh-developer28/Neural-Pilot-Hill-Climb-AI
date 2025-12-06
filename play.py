# play.py

import os
import sys
import pygame
import numpy as np

# Add the 'src' directory to the path to import local modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import the environment (no need for the DRL agent)
from src.env.hcr_env import HCREnv

def play_game():
    """Runs the Hill Climb Racing environment with manual keyboard controls."""
    
    # 1. Initialization
    env = HCREnv()
    state, info = env.reset()
    running = True
    print("Manual Game Started. Use LEFT and RIGHT arrow keys to control the car.")
    
    # 2. Main Game Loop
    while running:
        # 3. Process Input Events (Necessary to close the window)
        action = 2 # Default action: Do Nothing
        keys = pygame.key.get_pressed()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
        # 4. Check for Control Input
        if keys[pygame.K_RIGHT]:
            action = 0 # Gas
        elif keys[pygame.K_LEFT]:
            action = 1 # Brake
        
        # 5. Step the Environment
        state, reward, terminated, truncated, info = env.step(action)
        
        # 6. Render the Game
        env.render()
        
        # 7. Check for Game Over
        if terminated or truncated:
            # Print the score cleanly
            print("Game Over! Max Distance: " + str(env.max_distance) + " m")
            
            # Allow the player to view the final state briefly
            pygame.time.wait(3000) 
            running = False # End the loop
            
    # 8. Clean up and Exit
    env.close()
    
    sys.exit() 

if __name__ == "__main__":
    try:
        play_game()
    except Exception as e:
        if "can only concatenate tuple" not in str(e):
             print(f"An unexpected error occurred: {e}")
             
        if pygame.get_init():
            pygame.quit()
        sys.exit(1)