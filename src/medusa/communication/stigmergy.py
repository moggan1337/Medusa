"""Stigmergic Communication"""
import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from collections import defaultdict

from medusa.core.types import Vector2D, PheromoneType


class PheromoneManager:
    """Manages pheromone deposition, diffusion, and evaporation"""
    def __init__(
        self,
        grid_resolution: float = 1.0,
        diffusion_rate: float = 0.1,
        evaporation_rate: float = 0.01,
        max_concentration: float = 1.0
    ):
        self.grid_resolution = grid_resolution
        self.diffusion_rate = diffusion_rate
        self.evaporation_rate = evaporation_rate
        self.max_concentration = max_concentration
        self.grids: Dict[PheromoneType, Optional[np.ndarray]] = {
            ptype: None for ptype in PheromoneType
        }
        self.width = 0
        self.height = 0
        self.bounds = (0.0, 1000.0, 0.0, 1000.0)
        self.stats = {'total_deposits': 0, 'total_evaporated': 0}
    
    def initialize_grid(self, bounds: Tuple[float, float, float, float]) -> None:
        self.bounds = bounds
        self.width = int((bounds[1] - bounds[0]) / self.grid_resolution)
        self.height = int((bounds[3] - bounds[2]) / self.grid_resolution)
        for ptype in PheromoneType:
            self.grids[ptype] = np.zeros((self.height, self.width))
    
    def deposit(
        self,
        position: Vector2D,
        pheromone_type: PheromoneType,
        amount: float = 1.0,
        timestamp: int = 0
    ) -> None:
        if self.grids[pheromone_type] is None:
            return
        gx, gy = self._world_to_grid(position)
        if 0 <= gx < self.width and 0 <= gy < self.height:
            self.grids[pheromone_type][gy, gx] = min(
                self.max_concentration,
                self.grids[pheromone_type][gy, gx] + amount
            )
            self.stats['total_deposits'] += 1
    
    def sample(
        self,
        position: Vector2D,
        pheromone_type: Optional[PheromoneType] = None
    ) -> float:
        gx, gy = self._world_to_grid(position)
        if 0 <= gx < self.width and 0 <= gy < self.height:
            if pheromone_type:
                return float(self.grids[pheromone_type][gy, gx])
            else:
                total = 0.0
                for grid in self.grids.values():
                    if grid is not None:
                        total += grid[gy, gx]
                return total
        return 0.0
    
    def update(self, iteration: int) -> None:
        for ptype, grid in self.grids.items():
            if grid is None:
                continue
            for y in range(self.height):
                for x in range(self.width):
                    old_val = grid[y, x]
                    grid[y, x] *= (1 - self.evaporation_rate)
                    if old_val > 0 and grid[y, x] < 0.001:
                        self.stats['total_evaporated'] += 1
            self.grids[ptype] = np.clip(grid, 0, self.max_concentration)
    
    def _world_to_grid(self, position: Vector2D) -> Tuple[int, int]:
        return (
            int((position.x - self.bounds[0]) / self.grid_resolution),
            int((position.y - self.bounds[2]) / self.grid_resolution)
        )
    
    def get_statistics(self) -> Dict[str, any]:
        return {
            **self.stats,
            'current_concentration': float(np.mean([
                grid.mean() for grid in self.grids.values() if grid is not None
            ]))
        }


class StigmergicCommunication:
    """Stigmergic communication system"""
    def __init__(self, pheromone_manager: Optional[PheromoneManager] = None):
        self.pheromone_manager = pheromone_manager or PheromoneManager()
        self.active_signals: Dict[PheromoneType, List[Vector2D]] = {
            ptype: [] for ptype in PheromoneType
        }
    
    def setup_bounds(self, bounds: Tuple[float, float, float, float]) -> None:
        self.pheromone_manager.initialize_grid(bounds)
    
    def deposit_signal(
        self,
        agent_id: int,
        position: Vector2D,
        signal_type: PheromoneType,
        amount: float = 1.0
    ) -> None:
        self.pheromone_manager.deposit(position, signal_type, amount)
        self.active_signals[signal_type].append(position)
    
    def sense_signals(
        self,
        position: Vector2D,
        radius: float,
        signal_type: Optional[PheromoneType] = None
    ) -> List[Tuple[Vector2D, float, PheromoneType]]:
        signals = []
        signal_types = [signal_type] if signal_type else list(PheromoneType)
        
        for ptype in signal_types:
            grid = self.pheromone_manager.grids.get(ptype)
            if grid is None:
                continue
            
            gx, gy = self.pheromone_manager._world_to_grid(position)
            gr = max(1, int(radius / self.pheromone_manager.grid_resolution))
            
            for dx in range(-gr, gr + 1):
                for dy in range(-gr, gr + 1):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < self.pheromone_manager.width and 0 <= ny < self.pheromone_manager.height:
                        concentration = float(grid[ny, nx])
                        if concentration > 0.01:
                            world_x = self.pheromone_manager.bounds[0] + (nx + 0.5) * self.pheromone_manager.grid_resolution
                            world_y = self.pheromone_manager.bounds[2] + (ny + 0.5) * self.pheromone_manager.grid_resolution
                            world_pos = Vector2D(world_x, world_y)
                            distance = position.distance_to(world_pos)
                            if distance <= radius:
                                signals.append((world_pos, concentration, ptype))
        
        return signals
    
    def update(self, iteration: int) -> None:
        self.pheromone_manager.update(iteration)
    
    def get_statistics(self) -> Dict[str, any]:
        return {
            'pheromone_stats': self.pheromone_manager.get_statistics(),
        }
