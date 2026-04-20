"""Cellular Automata"""
import numpy as np
from typing import List, Optional, Dict, Any, Tuple, Callable, Dict as DictType
from dataclasses import dataclass


@dataclass
class CAConfig:
    width: int = 100
    height: int = 100
    cell_size: float = 1.0
    initial_density: float = 0.3
    birth_rule: Tuple[int, ...] = (3,)
    survival_rule: Tuple[int, ...] = (2, 3)
    diffusion_rate: float = 0.1
    decay_rate: float = 0.01
    enable_swarm_coupling: bool = True
    coupling_strength: float = 0.1


class CellularAutomata:
    """Cellular Automata with swarm coupling"""
    
    def __init__(self, config: Optional[CAConfig] = None):
        self.config = config or CAConfig()
        self.width = self.config.width
        self.height = self.config.height
        self.current: Optional[np.ndarray] = None
        self.next_state: Optional[np.ndarray] = None
        self.pheromone_layer: Optional[np.ndarray] = None
        self.swarm_positions: DictType[int, 'Vector2D'] = {}
        self.history: List[DictType[str, Any]] = []
        self.custom_rule: Optional[Callable] = None
        self._initialize()
    
    def _initialize(self) -> None:
        self.current = np.random.rand(self.height, self.width)
        mask = np.random.rand(self.height, self.width) > self.config.initial_density
        self.current[mask] = 0
        self.current[~mask] = 1
        self.next_state = np.zeros((self.height, self.width))
        self.pheromone_layer = np.zeros((self.height, self.width))
    
    def update(self) -> None:
        self._apply_rule()
        
        if self.config.diffusion_rate > 0:
            self._diffuse()
        
        if self.config.decay_rate > 0:
            self._decay()
        
        self.current, self.next_state = self.next_state, self.current
        self._record_history()
    
    def _apply_rule(self) -> None:
        for y in range(self.height):
            for x in range(self.width):
                neighbors = self._count_alive_neighbors(x, y)
                
                if self.current[y, x] > 0:
                    if neighbors in self.config.survival_rule:
                        self.next_state[y, x] = 1
                    else:
                        self.next_state[y, x] = 0
                else:
                    if neighbors in self.config.birth_rule:
                        self.next_state[y, x] = 1
        
        if self.config.enable_swarm_coupling:
            self._apply_swarm_coupling()
    
    def _count_alive_neighbors(self, x: int, y: int) -> int:
        count = 0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    if self.current[ny, nx] > 0:
                        count += 1
        return count
    
    def _apply_swarm_coupling(self) -> None:
        if not self.swarm_positions:
            return
        
        for agent_id, position in self.swarm_positions.items():
            gx = int(position.x / self.config.cell_size) % self.width
            gy = int(position.y / self.config.cell_size) % self.height
            self.next_state[gy, gx] = 1
            self.pheromone_layer[gy, gx] += self.config.coupling_strength
    
    def _diffuse(self) -> None:
        new_layer = self.pheromone_layer.copy()
        rate = self.config.diffusion_rate
        
        for y in range(1, self.height - 1):
            for x in range(1, self.width - 1):
                laplacian = (
                    self.pheromone_layer[y - 1, x] +
                    self.pheromone_layer[y + 1, x] +
                    self.pheromone_layer[y, x - 1] +
                    self.pheromone_layer[y, x + 1] -
                    4 * self.pheromone_layer[y, x]
                )
                new_layer[y, x] += rate * laplacian
        
        self.pheromone_layer = new_layer
    
    def _decay(self) -> None:
        self.pheromone_layer *= (1 - self.config.decay_rate)
        self.pheromone_layer = np.clip(self.pheromone_layer, 0, 1)
    
    def _record_history(self) -> None:
        snapshot = {
            'density': self.calculate_density(),
            'total_alive': len(self.get_alive_cells()),
            'avg_pheromone': float(np.mean(self.pheromone_layer))
        }
        self.history.append(snapshot)
    
    def couple_with_swarm(self, positions: DictType[int, 'Vector2D']) -> None:
        self.swarm_positions = positions
    
    def get_alive_cells(self) -> List[Tuple[int, int]]:
        cells = []
        for y in range(self.height):
            for x in range(self.width):
                if self.current[y, x] > 0:
                    cells.append((x, y))
        return cells
    
    def calculate_density(self) -> float:
        alive = np.sum(self.current > 0)
        return alive / (self.width * self.height)
    
    def calculate_entropy(self) -> float:
        unique, counts = np.unique(self.current, return_counts=True)
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        return entropy
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'width': self.width,
            'height': self.height,
            'density': self.calculate_density(),
            'entropy': self.calculate_entropy(),
            'total_alive': len(self.get_alive_cells()),
            'avg_pheromone': float(np.mean(self.pheromone_layer)),
            'history_length': len(self.history)
        }


# Common patterns
class LifePatterns:
    @staticmethod
    def glider() -> np.ndarray:
        return np.array([
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 1]
        ], dtype=int)
    
    @staticmethod
    def blinker() -> np.ndarray:
        return np.array([[1, 1, 1]], dtype=int)
