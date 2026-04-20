"""Environment with pheromone fields"""
import numpy as np
from typing import List, Optional, Dict, Tuple, Any
from collections import defaultdict, deque

from medusa.core.types import Vector2D, PheromoneType, Pheromone


class PheromoneField:
    """Stigmergic communication using pheromone fields"""
    
    def __init__(
        self,
        diffusion_rate: float = 0.1,
        evaporation_rate: float = 0.01,
        max_concentration: float = 1.0
    ):
        self.diffusion_rate = diffusion_rate
        self.evaporation_rate = evaporation_rate
        self.max_concentration = max_concentration
        
        self.grid_resolution = 10.0
        self.grid: Dict[Tuple[int, int], List[Pheromone]] = {}
        
        self.pheromones: Dict[PheromoneType, List[Pheromone]] = {
            ptype: [] for ptype in PheromoneType
        }
        
        self.total_deposits = 0
        self.total_evaporated = 0
        
        self.width = 0
        self.height = 0
        self.bounds = (0.0, 1000.0, 0.0, 1000.0)
    
    def initialize_grid(self, bounds: Tuple[float, float, float, float]) -> None:
        self.bounds = bounds
        self.width = int((bounds[1] - bounds[0]) / self.grid_resolution)
        self.height = int((bounds[3] - bounds[2]) / self.grid_resolution)
    
    def deposit(
        self,
        position: Vector2D,
        pheromone_type: PheromoneType,
        concentration: float = 1.0,
        timestamp: int = 0
    ) -> None:
        pheromone = Pheromone(
            position=position,
            pheromone_type=pheromone_type,
            concentration=min(concentration, self.max_concentration),
            timestamp=timestamp
        )
        
        grid_key = self._position_to_grid(position)
        if grid_key not in self.grid:
            self.grid[grid_key] = []
        self.grid[grid_key].append(pheromone)
        
        self.pheromones[pheromone_type].append(pheromone)
        self.total_deposits += 1
    
    def get_in_radius(
        self,
        position: Vector2D,
        radius: float,
        pheromone_type: Optional[PheromoneType] = None
    ) -> List[Tuple[Vector2D, float, PheromoneType]]:
        results = []
        grid_keys = self._get_grid_keys_in_radius(position, radius)
        
        for key in grid_keys:
            if key in self.grid:
                for pheromone in self.grid[key]:
                    distance = position.distance_to(pheromone.position)
                    if distance <= radius:
                        if pheromone_type is None or pheromone.pheromone_type == pheromone_type:
                            results.append((
                                pheromone.position,
                                pheromone.concentration,
                                pheromone.pheromone_type
                            ))
        
        return results
    
    def update(self, iteration: int) -> None:
        to_remove = []
        
        for ptype, p_list in self.pheromones.items():
            new_list = []
            
            for pheromone in p_list:
                pheromone.concentration -= self.evaporation_rate
                pheromone.timestamp = iteration
                
                if pheromone.concentration > 0.001:
                    new_list.append(pheromone)
                else:
                    to_remove.append((pheromone, ptype))
            
            self.pheromones[ptype] = new_list
        
        self._cleanup_grid(to_remove)
        self.total_evaporated = len(to_remove)
    
    def _cleanup_grid(self, to_remove: List[Tuple[Pheromone, PheromoneType]]) -> None:
        for pheromone, _ in to_remove:
            grid_key = self._position_to_grid(pheromone.position)
            if grid_key in self.grid:
                try:
                    self.grid[grid_key].remove(pheromone)
                    if not self.grid[grid_key]:
                        del self.grid[grid_key]
                except ValueError:
                    pass
    
    def _position_to_grid(self, position: Vector2D) -> Tuple[int, int]:
        return (
            int(position.x / self.grid_resolution),
            int(position.y / self.grid_resolution)
        )
    
    def _get_grid_keys_in_radius(
        self, position: Vector2D, radius: float
    ) -> List[Tuple[int, int]]:
        center_key = self._position_to_grid(position)
        grid_radius = int(radius / self.grid_resolution) + 1
        
        keys = []
        for dx in range(-grid_radius, grid_radius + 1):
            for dy in range(-grid_radius, grid_radius + 1):
                keys.append((center_key[0] + dx, center_key[1] + dy))
        
        return keys
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'total_pheromones': sum(len(v) for v in self.pheromones.values()),
            'total_deposits': self.total_deposits,
            'total_evaporated': self.total_evaporated
        }


class SpatialHash:
    """Spatial hash grid for efficient neighbor queries"""
    
    def __init__(self, cell_size: float):
        self.cell_size = cell_size
        self.grid: Dict[Tuple[int, int], set] = defaultdict(set)
        self.positions: Dict[int, Vector2D] = {}
    
    def _get_cell(self, position: Vector2D) -> Tuple[int, int]:
        return (
            int(position.x / self.cell_size),
            int(position.y / self.cell_size)
        )
    
    def insert(self, agent_id: int, position: Vector2D) -> None:
        cell = self._get_cell(position)
        self.grid[cell].add(agent_id)
        self.positions[agent_id] = position
    
    def remove(self, agent_id: int) -> None:
        if agent_id in self.positions:
            position = self.positions[agent_id]
            cell = self._get_cell(position)
            self.grid[cell].discard(agent_id)
            del self.positions[agent_id]
    
    def get_nearby(self, position: Vector2D, radius: float) -> List[int]:
        nearby = []
        cell_radius = int(radius / self.cell_size) + 1
        center_cell = self._get_cell(position)
        
        for dx in range(-cell_radius, cell_radius + 1):
            for dy in range(-cell_radius, cell_radius + 1):
                cell = (center_cell[0] + dx, center_cell[1] + dy)
                for agent_id in self.grid[cell]:
                    if agent_id in self.positions:
                        dist = position.distance_to(self.positions[agent_id])
                        if dist <= radius:
                            nearby.append(agent_id)
        
        return nearby
    
    def clear(self) -> None:
        self.grid.clear()
        self.positions.clear()


class Environment:
    """Environment that agents operate in"""
    
    def __init__(
        self,
        bounds: Tuple[float, float, float, float] = (0, 1000, 0, 1000),
        enable_pheromones: bool = True,
        enable_resources: bool = True
    ):
        self.bounds = bounds
        self.iteration = 0
        
        self.pheromone_field = PheromoneField() if enable_pheromones else None
        
        if self.pheromone_field:
            self.pheromone_field.initialize_grid(bounds)
        
        self.agents: Dict[int, 'Agent'] = {}
        self.spatial_hash = SpatialHash(50.0)
        
        self.resources: List[Tuple[Vector2D, float]] = []
        self.obstacles: List[Tuple[Vector2D, float]] = []
        
        self.stats = {
            'collisions': 0,
            'resource_collected': 0,
            'steps': 0
        }
    
    def add_agent(self, agent: 'Agent') -> None:
        self.agents[agent.id] = agent
        self.spatial_hash.insert(agent.id, agent.position)
    
    def remove_agent(self, agent_id: int) -> None:
        if agent_id in self.agents:
            del self.agents[agent_id]
    
    def add_resource(self, position: Vector2D, amount: float = 100.0) -> None:
        self.resources.append((position, amount))
        
        if self.pheromone_field:
            self.pheromone_field.deposit(
                position, PheromoneType.FOOD, amount / 100.0, self.iteration
            )
    
    def add_obstacle(self, position: Vector2D, radius: float = 20.0) -> None:
        self.obstacles.append((position, radius))
    
    def update(self, delta_time: float = 1.0) -> None:
        self.iteration += 1
        self.stats['steps'] = self.iteration
        
        if self.pheromone_field:
            self.pheromone_field.update(self.iteration)
        
        self.spatial_hash.clear()
        for agent in self.agents.values():
            self.spatial_hash.insert(agent.id, agent.position)
        
        self._check_resource_collection()
        self._detect_collisions()
    
    def _check_resource_collection(self) -> None:
        if not self.resources:
            return
        
        collection_radius = 10.0
        to_remove = []
        
        for i, (res_pos, amount) in enumerate(self.resources):
            for agent in self.agents.values():
                distance = agent.position.distance_to(res_pos)
                if distance < collection_radius:
                    agent.state.fitness += amount / 100.0
                    self.stats['resource_collected'] += amount
                    to_remove.append(i)
                    break
        
        for i in sorted(set(to_remove), reverse=True):
            self.resources.pop(i)
    
    def _detect_collisions(self) -> None:
        collision_radius = 5.0
        checked = set()
        
        for agent_id, agent in self.agents.items():
            nearby = self.spatial_hash.get_nearby(agent.position, collision_radius)
            
            for other_id in nearby:
                if other_id <= agent_id:
                    continue
                
                pair = (agent_id, other_id)
                if pair in checked:
                    continue
                
                other = self.agents.get(other_id)
                if other:
                    distance = agent.position.distance_to(other.position)
                    if distance < collision_radius:
                        self.stats['collisions'] += 1
                        checked.add(pair)
    
    def initialize_resources(
        self, num_resources: int, min_amount: float = 50.0, max_amount: float = 100.0
    ) -> None:
        min_x, max_x, min_y, max_y = self.bounds
        
        for _ in range(num_resources):
            x = np.random.uniform(min_x, max_x)
            y = np.random.uniform(min_y, max_y)
            amount = np.random.uniform(min_amount, max_amount)
            self.add_resource(Vector2D(x, y), amount)
    
    def initialize_obstacles(
        self, num_obstacles: int, min_radius: float = 10.0, max_radius: float = 50.0
    ) -> None:
        min_x, max_x, min_y, max_y = self.bounds
        
        for _ in range(num_obstacles):
            x = np.random.uniform(min_x + max_radius, max_x - max_radius)
            y = np.random.uniform(min_y + max_radius, max_y - max_radius)
            radius = np.random.uniform(min_radius, max_radius)
            self.add_obstacle(Vector2D(x, y), radius)
    
    def get_neighbors(
        self, position: Vector2D, radius: float
    ) -> List[Tuple[int, 'Agent']]:
        nearby_ids = self.spatial_hash.get_nearby(position, radius)
        return [(id, self.agents[id]) for id in nearby_ids if id in self.agents]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'bounds': self.bounds,
            'iteration': self.iteration,
            'num_agents': len(self.agents),
            'num_resources': len(self.resources),
            'num_obstacles': len(self.obstacles),
            'pheromone_stats': self.pheromone_field.get_statistics() if self.pheromone_field else {},
            'stats': self.stats
        }


class CellGrid:
    """Cellular automata grid"""
    
    def __init__(
        self,
        width: int,
        height: int,
        cell_size: float = 10.0
    ):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        
        self.current = np.zeros((height, width), dtype=np.float32)
        self.next_state = np.zeros((height, width), dtype=np.float32)
        
        self.agents_present: Dict[Tuple[int, int], List[int]] = {}
    
    def world_to_grid(self, position: Vector2D) -> Tuple[int, int]:
        x = int(position.x / self.cell_size)
        y = int(position.y / self.cell_size)
        return (
            max(0, min(self.width - 1, x)),
            max(0, min(self.height - 1, y))
        )
    
    def grid_to_world(self, gx: int, gy: int) -> Vector2D:
        return Vector2D(
            (gx + 0.5) * self.cell_size,
            (gy + 0.5) * self.cell_size
        )
    
    def set_cell(self, x: int, y: int, value: float) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            self.current[y, x] = value
    
    def get_cell(self, x: int, y: int) -> float:
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.current[y, x]
        return 0.0
    
    def update(self) -> None:
        self.current *= 0.99
