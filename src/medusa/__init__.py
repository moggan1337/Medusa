"""Medusa - Swarm Intelligence with Emergent Computation"""
__version__ = "1.0.0"
__author__ = "Medusa Team"

from medusa.core.agent import Agent
from medusa.core.swarm import Swarm, SwarmConfig
from medusa.core.environment import Environment, PheromoneField
from medusa.core.simulation import Simulation, SimulationConfig
from medusa.core.types import Vector2D, AgentType, PheromoneType

__all__ = [
    "Agent",
    "Swarm",
    "SwarmConfig",
    "Environment",
    "PheromoneField",
    "Simulation",
    "SimulationConfig",
    "Vector2D",
    "AgentType",
    "PheromoneType",
]
