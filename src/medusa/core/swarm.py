"""Swarm coordination"""
import numpy as np
from typing import List, Optional, Dict, Callable, Any, Tuple
from dataclasses import dataclass, field

from medusa.core.agent import Agent
from medusa.core.types import AgentType, Vector2D, Task, EmergentPattern


@dataclass
class SwarmConfig:
    num_agents: int = 100
    bounds: Tuple[float, float, float, float] = (0, 1000, 0, 1000)
    vision_range: float = 50.0
    speed: float = 2.0
    initial_energy: float = 100.0
    communication_range: float = 30.0
    enable_task_allocation: bool = True
    enable_pattern_detection: bool = True
    pattern_detection_interval: int = 100
    use_multiprocessing: bool = False
    num_workers: Optional[int] = None


class Swarm:
    """Coordinates multiple agents for collective behavior"""
    
    def __init__(self, config: SwarmConfig):
        self.config = config
        self.agents: Dict[int, Agent] = {}
        self.tasks: Dict[str, Task] = {}
        self.role_assignments: Dict[int, AgentType] = {}
        
        self.metrics = {
            'total_distance': 0.0,
            'tasks_completed': 0,
            'collisions': 0,
            'pheromone_deposits': 0,
        }
        
        self.pattern_history: List[EmergentPattern] = []
        self.last_pattern_check = 0
    
    def add_agent(self, agent: Agent) -> None:
        self.agents[agent.id] = agent
        self.role_assignments[agent.id] = agent.agent_type
        
    def remove_agent(self, agent_id: int) -> None:
        if agent_id in self.agents:
            del self.agents[agent_id]
            del self.role_assignments[agent_id]
    
    def initialize_agents(
        self,
        environment: 'Environment',
        agent_factory: Callable[[Vector2D], Agent]
    ) -> None:
        bounds = self.config.bounds
        min_x, max_x, min_y, max_y = bounds
        
        for _ in range(self.config.num_agents):
            x = np.random.uniform(min_x, max_x)
            y = np.random.uniform(min_y, max_y)
            position = Vector2D(x, y)
            
            agent = agent_factory(position)
            self.add_agent(agent)
            
            if hasattr(environment, 'add_agent'):
                environment.add_agent(agent)
    
    def update(self, environment: 'Environment', delta_time: float = 1.0) -> None:
        iteration = getattr(environment, 'iteration', 0)
        
        for agent in list(self.agents.values()):
            neighbors = agent.get_neighbors(
                list(self.agents.values()),
                self.config.communication_range
            )
            agent.state.neighborhood = [n.id for n in neighbors]
            agent.state.local_density = len(neighbors) / (
                np.pi * self.config.communication_range ** 2
            )
            
            agent.update(environment, delta_time)
            self.metrics['total_distance'] += agent.velocity.magnitude() * delta_time
        
        if (self.config.enable_pattern_detection and 
            iteration - self.last_pattern_check >= self.config.pattern_detection_interval):
            patterns = self._detect_emergent_patterns(environment)
            self.pattern_history.extend(patterns)
            self.last_pattern_check = iteration
    
    def _detect_emergent_patterns(self, environment: 'Environment') -> List[EmergentPattern]:
        patterns = []
        
        clustering = self._detect_clustering()
        if clustering['detected']:
            patterns.append(EmergentPattern(
                name="Cluster Formation",
                description="Agents have formed stable clusters",
                trigger_conditions=["High local density", "Pheromone attraction"],
                stability=clustering['stability'],
                complexity=3,
                iterations_to_appear=getattr(environment, 'iteration', 0),
                metadata=clustering
            ))
        
        migration = self._detect_migration()
        if migration['detected']:
            patterns.append(EmergentPattern(
                name="Swarm Migration",
                description="Collective movement toward a goal",
                trigger_conditions=["Food source detected", "Environmental pressure"],
                stability=migration['stability'],
                complexity=4,
                iterations_to_appear=getattr(environment, 'iteration', 0),
                metadata=migration
            ))
        
        return patterns
    
    def _detect_clustering(self) -> Dict[str, Any]:
        if len(self.agents) < 10:
            return {'detected': False}
        
        positions = [a.position for a in self.agents.values()]
        positions_array = np.array([[p.x, p.y] for p in positions])
        
        center = np.mean(positions_array, axis=0)
        distances = np.linalg.norm(positions_array - center, axis=1)
        density_variance = np.var(distances)
        
        if density_variance < 1000:
            return {
                'detected': True,
                'stability': 1.0 - min(density_variance / 1000, 1.0),
                'num_clusters': self._count_clusters(positions, 50)
            }
        
        return {'detected': False}
    
    def _count_clusters(self, positions: List[Vector2D], threshold: float) -> int:
        visited = set()
        clusters = 0
        
        for i, pos in enumerate(positions):
            if i not in visited:
                cluster = {i}
                queue = [i]
                
                while queue:
                    current = queue.pop(0)
                    for j, other in enumerate(positions):
                        if j not in cluster and pos.distance_to(other) < threshold:
                            cluster.add(j)
                            queue.append(j)
                
                visited.update(cluster)
                clusters += 1
        
        return clusters
    
    def _detect_migration(self) -> Dict[str, Any]:
        if len(self.agents) < 5:
            return {'detected': False}
        
        velocities = [a.velocity for a in self.agents.values()]
        avg_velocity = sum((v.x for v in velocities), 0) / len(velocities)
        avg_velocity_y = sum((v.y for v in velocities), 0) / len(velocities)
        
        avg_vel_mag = np.sqrt(avg_velocity ** 2 + avg_velocity_y ** 2)
        
        if avg_vel_mag > 0.5:
            return {
                'detected': True,
                'direction': np.arctan2(avg_velocity_y, avg_velocity),
                'speed': avg_vel_mag,
                'stability': min(avg_vel_mag / 2, 1.0)
            }
        
        return {'detected': False}
    
    def add_task(self, task: Task) -> None:
        self.tasks[task.task_id] = task
    
    def complete_task(self, task_id: str) -> None:
        if task_id in self.tasks:
            self.tasks[task_id].completed = True
            self.metrics['tasks_completed'] += 1
    
    def get_metrics(self) -> Dict[str, Any]:
        return {
            **self.metrics,
            'num_agents': len(self.agents),
            'num_tasks': len(self.tasks),
            'tasks_remaining': sum(1 for t in self.tasks.values() if not t.completed),
            'active_patterns': len(self.pattern_history),
            'fitness': self.get_fitness(),
        }
    
    def get_fitness(self) -> float:
        if not self.agents:
            return 0.0
        total_fitness = sum(a.state.fitness for a in self.agents.values())
        return total_fitness / len(self.agents)
