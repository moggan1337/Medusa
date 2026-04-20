"""Agent implementation"""
import numpy as np
import random
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

from medusa.core.types import Vector2D, AgentType, AgentState, PheromoneType


class Agent:
    """Base Agent class for swarm intelligence"""
    next_id = 0
    
    def __init__(
        self,
        position: Vector2D,
        agent_type: AgentType = AgentType.EXPLORER,
        vision_range: float = 50.0,
        speed: float = 2.0,
        energy: float = 100.0,
    ):
        self.id = Agent.next_id
        Agent.next_id += 1
        
        self.position = position.copy() if isinstance(position, Vector2D) else Vector2D(*position)
        self.velocity = Vector2D.random() * speed
        self.agent_type = agent_type
        self.vision_range = vision_range
        self.base_speed = speed
        
        self.state = AgentState(
            position=self.position,
            velocity=self.velocity,
            energy=energy
        )
        
        self.target: Optional[Vector2D] = None
        self.personal_pheromone_timer = 0
    
    @property
    def x(self) -> float:
        return self.position.x
    
    @property
    def y(self) -> float:
        return self.position.y
    
    def update(self, environment: 'Environment', delta_time: float = 1.0) -> None:
        self.state.age += 1
        self.state.position = self.position.copy()
        self.state.velocity = self.velocity.copy()
        self.state.heading = self.velocity.angle()
        
        self.state.energy -= 0.01 * self.velocity.magnitude()
        
        self._execute_behavior(environment, delta_time)
        
        new_position = self.position + self.velocity * delta_time
        
        if environment.bounds:
            new_position = self._clamp_to_bounds(new_position, environment.bounds)
        
        self.position = new_position
    
    def _execute_behavior(self, environment: 'Environment', delta_time: float) -> None:
        steering = self._calculate_steering(environment)
        self.velocity = self.velocity + steering * delta_time
        
        speed = self.velocity.magnitude()
        if speed > self.base_speed:
            self.velocity = self.velocity.normalize() * self.base_speed
        elif speed < 0.1:
            self.velocity = Vector2D.random() * self.base_speed * 0.5
    
    def _calculate_steering(self, environment: 'Environment') -> Vector2D:
        steering = self._sense_pheromones(environment)
        steering = steering + self._avoid_boundaries(environment) * 2.0
        return steering
    
    def _sense_pheromones(self, environment: 'Environment') -> Vector2D:
        if not hasattr(environment, 'pheromone_field') or environment.pheromone_field is None:
            return Vector2D.random() * 0.1
        
        pheromones = environment.pheromone_field.get_in_radius(
            self.position, self.vision_range
        )
        
        if not pheromones:
            return Vector2D.random() * 0.1
        
        total_force = Vector2D(0, 0)
        total_weight = 0.0
        
        for p_pos, concentration, p_type in pheromones:
            direction = p_pos - self.position
            distance = direction.magnitude()
            
            if distance > 0:
                weight = concentration / (distance + 1)
                total_force = total_force + direction.normalize() * weight
                total_weight += weight
        
        if total_weight > 0:
            return total_force.normalize() * min(total_weight, 1.0)
        
        return Vector2D(0, 0)
    
    def _avoid_boundaries(self, environment: 'Environment') -> Vector2D:
        if not environment.bounds:
            return Vector2D(0, 0)
        
        min_x, max_x, min_y, max_y = environment.bounds
        margin = self.vision_range * 0.5
        force = Vector2D(0, 0)
        
        if self.position.x < min_x + margin:
            force.x = (min_x + margin - self.position.x) / margin
        elif self.position.x > max_x - margin:
            force.x = -(self.position.x - max_x + margin) / margin
            
        if self.position.y < min_y + margin:
            force.y = (min_y + margin - self.position.y) / margin
        elif self.position.y > max_y - margin:
            force.y = -(self.position.y - max_y + margin) / margin
        
        return force
    
    def _clamp_to_bounds(
        self, position: Vector2D, bounds: Tuple[float, float, float, float]
    ) -> Vector2D:
        min_x, max_x, min_y, max_y = bounds
        return Vector2D(
            max(min_x, min(max_x, position.x)),
            max(min_y, min(max_y, position.y))
        )
    
    def wander(self, angle_change: float = 0.5) -> None:
        self.state.heading += random.uniform(-angle_change, angle_change)
        self.velocity = Vector2D.from_angle(self.state.heading, self.base_speed)
    
    def get_neighbors(
        self, agents: List['Agent'], radius: Optional[float] = None
    ) -> List['Agent']:
        radius = radius or self.vision_range
        neighbors = []
        
        for agent in agents:
            if agent.id != self.id:
                distance = self.position.distance_to(agent.position)
                if distance < radius:
                    neighbors.append(agent)
        
        return neighbors
    
    def compute_separation(
        self, neighbors: List['Agent'], radius: Optional[float] = None
    ) -> Vector2D:
        radius = radius or self.vision_range * 0.5
        steer = Vector2D(0, 0)
        
        for neighbor in neighbors:
            distance = self.position.distance_to(neighbor.position)
            if distance < radius and distance > 0:
                diff = self.position - neighbor.position
                steer = steer + diff.normalize() / distance
        
        if steer.magnitude() > 0:
            steer = steer.normalize() * self.base_speed - self.velocity
            steer = steer.normalize() * 0.1
        
        return steer


from typing import Tuple
