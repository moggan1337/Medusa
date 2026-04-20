"""Simulation runner"""
import time
import logging
from typing import List, Optional, Callable, Dict, Any
from dataclasses import dataclass
from pathlib import Path

from medusa.core.swarm import Swarm, SwarmConfig
from medusa.core.environment import Environment
from medusa.core.types import Vector2D


logger = logging.getLogger(__name__)


@dataclass
class SimulationConfig:
    bounds: tuple = (0, 1000, 0, 1000)
    enable_pheromones: bool = True
    enable_resources: bool = True
    num_agents: int = 100
    agent_vision_range: float = 50.0
    agent_speed: float = 2.0
    num_resources: int = 20
    max_iterations: int = 1000
    delta_time: float = 1.0
    log_interval: int = 100
    save_results: bool = False
    results_dir: str = "./results"


class Simulation:
    """Main simulation runner"""
    
    def __init__(self, config: Optional[SimulationConfig] = None):
        self.config = config or SimulationConfig()
        
        self.environment = Environment(
            bounds=self.config.bounds,
            enable_pheromones=self.config.enable_pheromones,
            enable_resources=self.config.enable_resources
        )
        
        self.swarm_config = SwarmConfig(
            num_agents=self.config.num_agents,
            bounds=self.config.bounds,
            vision_range=self.config.agent_vision_range,
            speed=self.config.agent_speed,
        )
        
        self.swarm = Swarm(self.swarm_config)
        
        self.running = False
        self.paused = False
        self.iteration = 0
        
        self.history: Dict[str, List[Any]] = {
            'iterations': [],
            'fitness': [],
            'resources_collected': [],
            'collisions': [],
        }
        
        self.step_callbacks: List[Callable] = []
        self._setup_results_dir()
    
    def _setup_results_dir(self) -> None:
        if self.config.save_results:
            Path(self.config.results_dir).mkdir(parents=True, exist_ok=True)
    
    def initialize(self) -> None:
        logger.info(f"Initializing simulation with {self.config.num_agents} agents")
        
        if self.config.enable_resources:
            self.environment.initialize_resources(self.config.num_resources)
        
        self.swarm.initialize_agents(
            self.environment,
            self._create_agent
        )
        
        logger.info(f"Simulation initialized: {len(self.swarm.agents)} agents")
    
    def _create_agent(self, position: Vector2D) -> 'Agent':
        from medusa.core.agent import Agent
        from medusa.core.types import AgentType
        
        agent_type = list(AgentType)[hash(position.x + position.y) % len(AgentType)]
        
        return Agent(
            position=position,
            agent_type=agent_type,
            vision_range=self.config.agent_vision_range,
            speed=self.config.agent_speed
        )
    
    def step(self) -> bool:
        if not self.running or self.paused:
            return self.running
        
        self.swarm.update(self.environment, self.config.delta_time)
        self.environment.update(self.config.delta_time)
        
        self._collect_data()
        
        self.iteration += 1
        self.environment.iteration = self.iteration
        
        if self.iteration >= self.config.max_iterations:
            self.running = False
        
        for callback in self.step_callbacks:
            callback(self)
        
        return self.running
    
    def run(self) -> Dict[str, Any]:
        self.start()
        
        while self.running:
            if not self.step():
                break
        
        return self.get_results()
    
    def start(self) -> None:
        if not self.swarm.agents:
            self.initialize()
        
        self.running = True
        self.paused = False
        logger.info("Simulation started")
    
    def pause(self) -> None:
        self.paused = True
        logger.info("Simulation paused")
    
    def resume(self) -> None:
        self.paused = False
        logger.info("Simulation resumed")
    
    def stop(self) -> None:
        self.running = False
        logger.info("Simulation stopped")
    
    def reset(self) -> None:
        self.running = False
        self.paused = False
        self.iteration = 0
        
        for key in self.history:
            self.history[key].clear()
        
        self.environment = Environment(
            bounds=self.config.bounds,
            enable_pheromones=self.config.enable_pheromones,
            enable_resources=self.config.enable_resources
        )
        
        self.swarm = Swarm(self.swarm_config)
        logger.info("Simulation reset")
    
    def _collect_data(self) -> None:
        if self.iteration % self.config.log_interval != 0:
            return
        
        metrics = self.swarm.get_metrics()
        
        self.history['iterations'].append(self.iteration)
        self.history['fitness'].append(self.swarm.get_fitness())
        self.history['resources_collected'].append(
            self.environment.stats['resource_collected']
        )
        self.history['collisions'].append(self.environment.stats['collisions'])
    
    def add_step_callback(self, callback: Callable) -> None:
        self.step_callbacks.append(callback)
    
    def get_state(self) -> Dict[str, Any]:
        return {
            'iteration': self.iteration,
            'running': self.running,
            'paused': self.paused,
            'num_agents': len(self.swarm.agents),
            'num_resources': len(self.environment.resources),
            'fitness': self.swarm.get_fitness(),
            'metrics': self.swarm.get_metrics()
        }
    
    def get_results(self) -> Dict[str, Any]:
        return {
            'config': {
                'num_agents': self.config.num_agents,
                'max_iterations': self.config.max_iterations,
                'bounds': self.config.bounds
            },
            'final_state': self.get_state(),
            'history': self.history,
            'final_metrics': self.swarm.get_metrics(),
            'environment': self.environment.to_dict()
        }
    
    def get_agent_positions(self) -> List[tuple]:
        return [(a.x, a.y) for a in self.swarm.agents.values()]
    
    def get_resource_positions(self) -> List[tuple]:
        return [(r[0].x, r[0].y, r[1]) for r in self.environment.resources]
