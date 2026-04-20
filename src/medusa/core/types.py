"""Type definitions"""
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Tuple, Dict, Any, Optional
import numpy as np


class AgentType(Enum):
    EXPLORER = auto()
    FORAGER = auto()
    WORKER = auto()
    GUARD = auto()
    SCOUT = auto()
    LEADER = auto()


class PheromoneType(Enum):
    FOOD = auto()
    DANGER = auto()
    HOME = auto()
    NEST = auto()
    TASK = auto()
    SOCIAL = auto()


@dataclass
class Vector2D:
    x: float = 0.0
    y: float = 0.0
    
    def __add__(self, other: 'Vector2D') -> 'Vector2D':
        return Vector2D(self.x + other.x, self.y + other.y)
    
    def __sub__(self, other: 'Vector2D') -> 'Vector2D':
        return Vector2D(self.x - other.x, self.y - other.y)
    
    def __mul__(self, scalar: float) -> 'Vector2D':
        return Vector2D(self.x * scalar, self.y * scalar)
    
    def __truediv__(self, scalar: float) -> 'Vector2D':
        return Vector2D(self.x / scalar, self.y / scalar)
    
    def magnitude(self) -> float:
        return np.sqrt(self.x ** 2 + self.y ** 2)
    
    def normalize(self) -> 'Vector2D':
        mag = self.magnitude()
        if mag < 1e-10:
            return Vector2D(0, 0)
        return Vector2D(self.x / mag, self.y / mag)
    
    def distance_to(self, other: 'Vector2D') -> float:
        return np.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)
    
    def angle(self) -> float:
        return np.arctan2(self.y, self.x)
    
    @staticmethod
    def from_angle(angle: float, magnitude: float = 1.0) -> 'Vector2D':
        return Vector2D(np.cos(angle) * magnitude, np.sin(angle) * magnitude)
    
    @staticmethod
    def random() -> 'Vector2D':
        import random
        return Vector2D(random.uniform(-1, 1), random.uniform(-1, 1))
    
    def dot(self, other: 'Vector2D') -> float:
        return self.x * other.x + self.y * other.y
    
    def copy(self) -> 'Vector2D':
        return Vector2D(self.x, self.y)


@dataclass
class AgentState:
    position: Vector2D = field(default_factory=Vector2D)
    velocity: Vector2D = field(default_factory=Vector2D)
    heading: float = 0.0
    energy: float = 100.0
    health: float = 100.0
    age: int = 0
    fitness: float = 0.0
    task_id: Optional[str] = None
    carrying: Optional[Any] = None
    target: Optional[Vector2D] = None
    local_density: float = 0.0
    neighborhood: List[int] = field(default_factory=list)


@dataclass
class Task:
    task_id: str
    position: Vector2D
    priority: float = 1.0
    difficulty: float = 1.0
    required_agents: int = 1
    deadline: Optional[int] = None
    completed: bool = False
    assigned_agents: List[int] = field(default_factory=list)


@dataclass
class EmergentPattern:
    name: str
    description: str
    trigger_conditions: List[str]
    stability: float
    complexity: int
    iterations_to_appear: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Pheromone:
    position: Vector2D
    pheromone_type: PheromoneType
    concentration: float
    decay_rate: float = 0.01
    timestamp: int = 0
