"""Particle Swarm Optimization"""
import numpy as np
import random
from typing import List, Optional, Dict, Any, Tuple, Callable
from dataclasses import dataclass


@dataclass
class PSOConfig:
    num_particles: int = 50
    num_iterations: int = 100
    inertia_weight: float = 0.729
    cognitive_coefficient: float = 1.494
    social_coefficient: float = 1.494
    max_velocity: float = 10.0
    min_velocity: float = -10.0
    use_global_neighborhood: bool = True
    neighborhood_size: int = 5
    bounds: Optional[Tuple[List[float], List[float]]] = None


class Particle:
    def __init__(
        self,
        particle_id: int,
        position: np.ndarray,
        velocity: np.ndarray
    ):
        self.id = particle_id
        self.position = position.copy()
        self.velocity = velocity.copy()
        self.best_position = position.copy()
        self.best_fitness = float('inf')
        self.fitness = float('inf')
        self.neighborhood_best_position: Optional[np.ndarray] = None
        self.neighborhood_best_fitness = float('inf')


class ParticleSwarmOptimizer:
    """Particle Swarm Optimization for continuous optimization"""
    
    def __init__(self, config: Optional[PSOConfig] = None):
        self.config = config or PSOConfig()
        self.dimension = 0
        self.particles: List[Particle] = []
        self.global_best_position: Optional[np.ndarray] = None
        self.global_best_fitness = float('inf')
        self.global_best_history: List[float] = []
        self.stats = {'evaluations': 0, 'convergence_iteration': None}
    
    def setup(self, dimension: int) -> None:
        self.dimension = dimension
        self.particles = []
        self._initialize_particles()
    
    def _initialize_particles(self) -> None:
        bounds = self.config.bounds
        
        for i in range(self.config.num_particles):
            if bounds:
                lower, upper = bounds
                position = np.array([
                    random.uniform(lower[d], upper[d])
                    for d in range(self.dimension)
                ])
                velocity = np.array([
                    random.uniform(-self.config.max_velocity, self.config.max_velocity)
                    for _ in range(self.dimension)
                ])
            else:
                position = np.random.randn(self.dimension)
                velocity = np.random.randn(self.dimension) * 0.1
            
            particle = Particle(i, position, velocity)
            self.particles.append(particle)
    
    def optimize(
        self,
        objective: Callable[[np.ndarray], float],
        callback: Optional[Callable] = None
    ) -> Tuple[np.ndarray, float]:
        if not self.particles:
            raise ValueError("PSO not initialized")
        
        for particle in self.particles:
            particle.fitness = objective(particle.position)
            particle.best_fitness = particle.fitness
            self.stats['evaluations'] += 1
        
        self._update_global_best()
        
        for iteration in range(self.config.num_iterations):
            for particle in self.particles:
                self._update_velocity(particle)
                particle.position += particle.velocity
                self._handle_boundaries(particle)
                particle.fitness = objective(particle.position)
                self.stats['evaluations'] += 1
                
                if particle.fitness < particle.best_fitness:
                    particle.best_position = particle.position.copy()
                    particle.best_fitness = particle.fitness
                
                if not self.config.use_global_neighborhood:
                    self._update_neighborhood_best(particle)
            
            self._update_global_best()
            self.global_best_history.append(self.global_best_fitness)
            
            if callback:
                callback(self, iteration)
        
        return self.global_best_position.copy(), self.global_best_fitness
    
    def _update_velocity(self, particle: Particle) -> None:
        r1 = np.random.rand(self.dimension)
        r2 = np.random.rand(self.dimension)
        
        cognitive = (
            self.config.cognitive_coefficient * r1 *
            (particle.best_position - particle.position)
        )
        
        if self.config.use_global_neighborhood and self.global_best_position is not None:
            social = (
                self.config.social_coefficient * r2 *
                (self.global_best_position - particle.position)
            )
        else:
            social = np.zeros(self.dimension)
        
        particle.velocity = (
            self.config.inertia_weight * particle.velocity +
            cognitive + social
        )
        
        particle.velocity = np.clip(
            particle.velocity,
            self.config.min_velocity,
            self.config.max_velocity
        )
    
    def _handle_boundaries(self, particle: Particle) -> None:
        if not self.config.bounds:
            return
        
        lower, upper = self.config.bounds
        
        for d in range(self.dimension):
            if particle.position[d] < lower[d]:
                particle.position[d] = lower[d]
                particle.velocity[d] *= -0.5
            elif particle.position[d] > upper[d]:
                particle.position[d] = upper[d]
                particle.velocity[d] *= -0.5
    
    def _update_global_best(self) -> None:
        for particle in self.particles:
            if particle.fitness < self.global_best_fitness:
                self.global_best_fitness = particle.fitness
                self.global_best_position = particle.position.copy()
                
                if self.stats['convergence_iteration'] is None:
                    self.stats['convergence_iteration'] = len(self.global_best_history)
    
    def _update_neighborhood_best(self, particle: Particle) -> None:
        neighbors = self._get_neighbors(particle)
        for neighbor in neighbors:
            if neighbor.best_fitness < particle.neighborhood_best_fitness:
                particle.neighborhood_best_fitness = neighbor.best_fitness
                particle.neighborhood_best_position = neighbor.best_position.copy()
    
    def _get_neighbors(self, particle: Particle) -> List[Particle]:
        idx = particle.id
        size = self.config.neighborhood_size
        half_size = size // 2
        neighbors = []
        for offset in range(-half_size, half_size + 1):
            if offset == 0:
                continue
            neighbor_idx = (idx + offset) % len(self.particles)
            neighbors.append(self.particles[neighbor_idx])
        return neighbors
    
    def get_particle_positions(self) -> np.ndarray:
        return np.array([p.position for p in self.particles])
    
    def get_fitness_values(self) -> np.ndarray:
        return np.array([p.fitness for p in self.particles])
    
    def get_statistics(self) -> Dict[str, Any]:
        fitnesses = [p.fitness for p in self.particles]
        return {
            **self.stats,
            'best_fitness': self.global_best_fitness,
            'mean_fitness': np.mean(fitnesses),
            'std_fitness': np.std(fitnesses),
        }
