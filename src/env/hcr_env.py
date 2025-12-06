# src/env/hcr_env.py

import pygame
import pymunk
import pymunk.pygame_util
import numpy as np
import gymnasium as gym
import random

# --- Configuration Constants (TUNED FOR MAX SPEED) ---
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
FPS = 15  # Drastically reduced for maximum training speed
GRAP_ACCEL = (0, -900)  
TERRAIN_POINTS = 50
CAR_MASS = 100
WHEEL_MASS = 10
WHEEL_RADIUS = 20
SPRING_STIFFNESS = 100000
SPRING_DAMPING = 10000
MAX_MOTOR_SPEED = 20
FUEL_CONSUMPTION = 0.05
MAX_FUEL = 100.0
CRASH_ANGLE = np.pi / 2 

class HCREnv(gym.Env):
    """
    Custom environment for Hill Climb Racing simulation using Pygame and Pymunk.
    """
    def __init__(self):
        super().__init__()
        
        # 1. Physics Space Setup
        self.space = pymunk.Space()
        self.space.gravity = GRAP_ACCEL
        
        # 2. Pygame Setup
        pygame.init()
        # Use SWSURFACE flag for maximum rendering compatibility
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SWSURFACE) 
        self.clock = pygame.time.Clock()
        self.draw_options = pymunk.pygame_util.DrawOptions(self.screen)
        
        # 3. Action and Observation Spaces
        self.action_space = gym.spaces.Discrete(3) 
        low = np.array([-np.inf] * 8)
        high = np.array([np.inf] * 8)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        
        # Internal variables
        self.car = None
        self.car_parts = []
        self.car_motors = []
        self.terrain = []
        self.fuel = MAX_FUEL
        self.max_distance = 0

    def _create_car(self, position):
        """Creates the car body, chassis, and wheels using Pymunk."""
        
        start_pos = pymunk.Vec2d(*position) 

        # 1. Chassis Body
        inertia = pymunk.moment_for_box(CAR_MASS, (80, 25))
        chassis_body = pymunk.Body(CAR_MASS, inertia)
        chassis_body.position = start_pos 
        chassis_shape = pymunk.Poly.create_box(chassis_body, (80, 25))
        chassis_shape.friction = 0.5
        chassis_shape.color = (0, 0, 255, 255) 
        self.space.add(chassis_body, chassis_shape)

        # 2. Wheels
        wheel_back_body = pymunk.Body(WHEEL_MASS, pymunk.moment_for_circle(WHEEL_MASS, 0, WHEEL_RADIUS))
        wheel_back_body.position = start_pos - (30, -10)
        
        wheel_front_body = pymunk.Body(WHEEL_MASS, pymunk.moment_for_circle(WHEEL_MASS, 0, WHEEL_RADIUS))
        wheel_front_body.position = start_pos + (30, -10)

        wheel_shape_back = pymunk.Circle(wheel_back_body, WHEEL_RADIUS)
        wheel_shape_front = pymunk.Circle(wheel_front_body, WHEEL_RADIUS)
        wheel_shape_back.friction = 1.5
        wheel_shape_front.friction = 1.5
        wheel_shape_back.color = wheel_shape_front.color = (50, 50, 50, 255) 
        self.space.add(wheel_back_body, wheel_shape_back, wheel_front_body, wheel_shape_front)
        
        # 3. Joints/Suspension (Damped Springs)
        spring_back = pymunk.DampedSpring(chassis_body, wheel_back_body, (-30, -10), (0, 0), 
                                          10, SPRING_STIFFNESS, SPRING_DAMPING)
        spring_front = pymunk.DampedSpring(chassis_body, wheel_front_body, (30, -10), (0, 0), 
                                           10, SPRING_STIFFNESS, SPRING_DAMPING)
        
        # 4. Motors (for forward/backward power)
        self.motor_back = pymunk.SimpleMotor(chassis_body, wheel_back_body, 0)
        self.motor_front = pymunk.SimpleMotor(chassis_body, wheel_front_body, 0)
        
        self.space.add(spring_back, spring_front, self.motor_back, self.motor_front)
        
        self.car = chassis_body
        self.car_parts = [chassis_body, wheel_back_body, wheel_front_body, spring_back, spring_front]
        self.car_motors = [self.motor_back, self.motor_front]


    def _create_terrain(self):
        """Generates the static hill terrain (polyline/segment shapes)."""
        
        points = [(0, 50)]
        x = 0
        y = 50
        
        for i in range(TERRAIN_POINTS):
            x += random.randint(100, 300) 
            y += random.randint(-150, 150) 
            y = max(20, y) 
            points.append((x, y))

        for i in range(len(points) - 1):
            segment = pymunk.Segment(self.space.static_body, points[i], points[i+1], 5)
            segment.friction = 1.0
            segment.color = (50, 200, 50, 255) 
            self.space.add(segment)
            self.terrain.append(segment)

    def _clear_space(self):
        """Removes all dynamic objects from the space."""
        for part in self.car_parts:
            if isinstance(part, (pymunk.Body, pymunk.Shape)):
                self.space.remove(part)
            else: 
                self.space.remove(part)
                
        for motor in self.car_motors:
            self.space.remove(motor)
            
        for segment in self.terrain:
            self.space.remove(segment)
        
        self.car_parts = []
        self.car_motors = []
        self.terrain = []
        self.car = None


    def _get_observation(self):
        """Extracts the numerical state features for the Neural Network."""
        if not self.car:
            return np.zeros(8, dtype=np.float32)

        x, y = self.car.position
        angle = self.car.angle
        vx, vy = self.car.velocity
        
        fuel = self.fuel
        
        # Terrain Look-Ahead (Simplified for now - returns a constant)
        terrain_1 = 0.0 
        terrain_2 = 0.0

        return np.array([x, y, angle, vx, vy, fuel, terrain_1, terrain_2], dtype=np.float32)
    
    def car_crashed(self):
        """Checks if the driver's neck broke."""
        angle = self.car.angle
        if abs(angle) > CRASH_ANGLE:
            return True
        if self.car.position.y < -100:
            return True
        return False


    def reset(self, seed=None, options=None):
        """Resets the environment for a new episode."""
        super().reset(seed=seed)
        
        self._clear_space()
        self._create_terrain()
        self._create_car(position=(100, 100)) 
        
        self.fuel = MAX_FUEL
        self.max_distance = 0
        
        initial_state = self._get_observation()
        return initial_state, {}

    def step(self, action):
        """Applies the action and advances the simulation by one step."""
        
        target_speed = 0
        fuel_used = 0
        if action == 0:  # Gas
            target_speed = MAX_MOTOR_SPEED
            fuel_used = FUEL_CONSUMPTION
        elif action == 1:  # Brake
            target_speed = -MAX_MOTOR_SPEED / 2
            fuel_used = FUEL_CONSUMPTION / 2
        
        self.fuel -= fuel_used
            
        for motor in self.car_motors:
            motor.rate = target_speed

        # Advance Physics
        self.space.step(1/FPS)
        
        # Calculate Reward
        current_x = self.car.position.x
        reward = current_x - self.max_distance 
        self.max_distance = max(self.max_distance, current_x)
        
        reward -= fuel_used * 0.1 
        
        # Check Termination Conditions (Done)
        terminated = False
        
        if self.fuel <= 0 or self.car_crashed():
            reward -= 5000 
            terminated = True
            
        # Extract Next State (S')
        next_state = self._get_observation()
        
        return next_state, reward, terminated, False, {} 

    def render(self):
        """Visualizes the current state of the environment."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        car_x = self.car.position.x
        
        # 1. Camera Offset: Center the view horizontally on the car
        offset_x = car_x - SCREEN_WIDTH / 2
        
        # 2. Clear screen
        self.screen.fill((173, 216, 230)) # Light Blue Sky
        
        # 3. Pymunk Drawing Setup (Y-axis inversion and camera offset)
        
        transform = (
            pymunk.Transform.translation(-offset_x, 0) @
            pymunk.Transform.scaling((1, -1)) @ 
            pymunk.Transform.translation(0, SCREEN_HEIGHT)
        )
        
        self.draw_options.transform = transform
        
        # Draw the physics objects (Car and Terrain)
        self.space.debug_draw(self.draw_options)

        # Restore the identity transform 
        self.draw_options.transform = pymunk.Transform.identity() 

        # 4. Display Info (Fuel, Distance)
        font = pygame.font.Font(None, 30)
        fuel_text = font.render(f'Fuel: {self.fuel:.1f}', True, (0, 0, 0))
        dist_text = font.render(f'Distance: {self.max_distance:.1f} m', True, (0, 0, 0))
        
        self.screen.blit(fuel_text, (10, 10))
        self.screen.blit(dist_text, (10, 40))
        
        # 5. Update Display (Using flip() for reliability)
        pygame.display.flip()
        self.clock.tick(FPS)
        
    def close(self):
        """Closes the environment."""
        pygame.quit()