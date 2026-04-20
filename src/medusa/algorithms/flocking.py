"""Flocking behaviors"""
import numpy as np
import random
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass

from medusa.core.types import Vector2D, AgentType


@dataclass
class FlockingConfig:
    num_agents: int = 100
    bounds: Tuple[float, float, float, float] = (0, 800, 600)
    separation_radius: float = 25.0
    alignment_radius: float = 50.0
    cohesion_radius: float = 50.0
    separation_weight: float = 1.5
    alignment_weight: float = 1.0
    cohesion_weight: float = 1.0
    max_speed: float = 4.0
    min_speed: float = 2.0
    max_force: float = 0.1
    enable_leader: bool = True


class Boid:
    """Boid agent"""
    def __init__(self, position: Vector2D, speed: float = 2.0):
        self.id = id(self)
        self.position = position.copy()
        self.velocity = Vector2D.random() * speed
        self.base_speed = speed
        self.wander_angle = 0.0
        self.is_leader = False


class FlockingAlgorithm:
    """Flocking algorithm based on Reynolds' Boids"""
    
    def __init__(self, config: Optional[FlockingConfig] = None):
        self.config = config or FlockingConfig()
        self.boids: Dict[int, Boid] = {}
        self.leader: Optional[Boid] = None
        self.predators: List[Boid] = []
        self.food_sources: List[Vector2D] = []
        self.stats = {
            'average_speed': 0.0,
            'average_density': 0.0,
        }
    
    def initialize(self, bounds: Optional[Tuple[float, float, float, float]] = None) -> None:
        bounds = bounds or self.config.bounds
        min_x, max_x, min_y, max_y = bounds
        
        for i in range(self.config.num_agents):
            x = random.uniform(min_x, max_x)
            y = random.uniform(min_y, max_y)
            position = Vector2D(x, y)
            
            boid = Boid(
                position=position,
                speed=random.uniform(self.config.min_speed, self.config.max_speed)
            )
            
            angle = random.uniform(0, 2 * np.pi)
            boid.velocity = Vector2D.from_angle(angle, boid.base_speed)
            
            self.boids[boid.id] = boid
            
            if self.config.enable_leader and i == 0:
                boid.is_leader = True
                self.leader = boid
    
    def update(self, delta_time: float = 1.0) -> None:
        forces = {}
        
        for boid in self.boids.values():
            neighbors = self._get_neighbors(boid)
            
            separation = self._compute_separation(boid, neighbors)
            alignment = self._compute_alignment(boid, neighbors)
            cohesion = self._compute_cohesion(boid, neighbors)
            boundary = self._avoid_boundaries(boid)
            wander = self._wander(boid)
            
            total_force = (
                separation * self.config.separation_weight +
                alignment * self.config.alignment_weight +
                cohesion * self.config.cohesion_weight +
                boundary * 2.0 +
                wander * 0.5
            )
            
            forces[boid.id] = total_force
        
        for boid in self.boids.values():
            force = forces[boid.id]
            
            force_mag = force.magnitude()
            if force_mag > self.config.max_force:
                force = force.normalize() * self.config.max_force
            
            boid.velocity = boid.velocity + force * delta_time
            
            speed = boid.velocity.magnitude()
            if speed > self.config.max_speed:
                boid.velocity = boid.velocity.normalize() * self.config.max_speed
            elif speed < self.config.min_speed:
                boid.velocity = boid.velocity.normalize() * self.config.min_speed
            
            boid.position = boid.position + boid.velocity * delta_time
            self._wrap_position(boid)
        
        self._update_statistics()
    
    def _get_neighbors(self, boid: Boid) -> List[Boid]:
        neighbors = []
        max_radius = max(
            self.config.separation_radius,
            self.config.alignment_radius,
            self.config.cohesion_radius
        )
        
        for other in self.boids.values():
            if other.id == boid.id:
                continue
            
            distance = boid.position.distance_to(other.position)
            if distance < max_radius:
                neighbors.append(other)
        
        return neighbors
    
    def _compute_separation(self, boid: Boid, neighbors: List[Boid]) -> Vector2D:
        steer = Vector2D(0, 0)
        count = 0
        
        for other in neighbors:
            distance = boid.position.distance_to(other.position)
            
            if distance < self.config.separation_radius and distance > 0:
                diff = boid.position - other.position
                steer = steer + diff.normalize() / distance
                count += 1
        
        if count > 0:
            steer = steer / count
            if steer.magnitude() > 0:
                steer = steer.normalize() * boid.base_speed - boid.velocity
                steer = steer.normalize() * 0.1
        
        return steer
    
    def _compute_alignment(self, boid: Boid, neighbors: List[Boid]) -> Vector2D:
        avg_velocity = Vector2D(0, 0)
        count = 0
        
        for other in neighbors:
            distance = boid.position.distance_to(other.position)
            
            if distance < self.config.alignment_radius:
                avg_velocity = avg_velocity + other.velocity
                count += 1
        
        if count > 0:
            avg_velocity = avg_velocity / count
            steer = avg_velocity - boid.velocity
            return steer.normalize() * 0.05
        
        return Vector2D(0, 0)
    
    def _compute_cohesion(self, boid: Boid, neighbors: List[Boid]) -> Vector2D:
        center = Vector2D(0, 0)
        count = 0
        
        for other in neighbors:
            distance = boid.position.distance_to(other.position)
            
            if distance < self.config.cohesion_radius:
                center = center + other.position
                count += 1
        
        if count > 0:
            center = center / count
            return self._seek(boid, center)
        
        return Vector2D(0, 0)
    
    def _seek(self, boid: Boid, target: Vector2D) -> Vector2D:
        desired = (target - boid.position).normalize() * boid.base_speed
        return (desired - boid.velocity).normalize() * 0.1
    
    def _avoid_boundaries(self, boid: Boid) -> Vector2D:
        min_x, max_x, min_y, max_y = self.config.bounds
        margin = 50.0
        steer = Vector2D(0, 0)
        
        if boid.position.x < min_x + margin:
            steer.x = (min_x + margin - boid.position.x) / margin
        elif boid.position.x > max_x - margin:
            steer.x = -(boid.position.x - max_x + margin) / margin
        
        if boid.position.y < min_y + margin:
            steer.y = (min_y + margin - boid.position.y) / margin
        elif boid.position.y > max_y - margin:
            steer.y = -(boid.position.y - max_y + margin) / margin
        
        return steer.normalize() * 0.1 if steer.magnitude() > 0 else steer
    
    def _wrap_position(self, boid: Boid) -> None:
        min_x, max_x, min_y, max_y = self.config.bounds
        width = max_x - min_x
        height = max_y - min_y
        
        if boid.position.x < min_x:
            boid.position.x = max_x - (min_x - boid.position.x)
        elif boid.position.x > max_x:
            boid.position.x = min_x + (boid.position.x - max_x)
        
        if boid.position.y < min_y:
            boid.position.y = max_y - (min_y - boid.position.y)
        elif boid.position.y > max_y:
            boid.position.y = min_y + (boid.position.y - max_y)
    
    def _wander(self, boid: Boid) -> Vector2D:
        boid.wander_angle += random.uniform(-0.3, 0.3)
        wander_radius = 20.0
        circle_center = boid.velocity.normalize() * wander_radius
        offset = Vector2D.from_angle(boid.wander_angle, wander_radius)
        return (circle_center + offset).normalize() * 0.1
    
    def _update_statistics(self) -> None:
        if not self.boids:
            return
        
        speeds = [b.velocity.magnitude() for b in self.boids.values()]
        self.stats['average_speed'] = np.mean(speeds)
        
        positions = np.array([[b.position.x, b.position.y] for b in self.boids.values()])
        center = np.mean(positions, axis=0)
        distances = np.linalg.norm(positions - center, axis=1)
        avg_distance = np.mean(distances)
        area = np.pi * avg_distance ** 2
        self.stats['average_density'] = len(self.boids) / area if area > 0 else 0
    
    def get_positions(self) -> np.ndarray:
        return np.array([[b.position.x, b.position.y] for b in self.boids.values()])
    
    def get_velocities(self) -> np.ndarray:
        return np.array([[b.velocity.x, b.velocity.y] for b in self.boids.values()])
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            **self.stats,
            'num_boids': len(self.boids),
            'has_leader': self.leader is not None
        }
