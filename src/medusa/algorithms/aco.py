"""Ant Colony Optimization"""
import numpy as np
import random
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass
from collections import defaultdict

from medusa.core.types import Vector2D


@dataclass
class ACOConfig:
    num_ants: int = 50
    num_iterations: int = 100
    alpha: float = 1.0
    beta: float = 2.0
    rho: float = 0.5
    Q: float = 100.0
    min_pheromone: float = 0.1
    max_pheromone: float = 10.0
    initial_pheromone: float = 1.0


class Ant:
    def __init__(self, ant_id: int, start: int):
        self.id = ant_id
        self.start = start
        self.current = start
        self.tour: List[int] = [start]
        self.length = 0.0
    
    def visit(self, node: int, distance: float) -> None:
        self.current = node
        self.tour.append(node)
        self.length += distance
    
    def reset(self, start: int) -> None:
        self.current = start
        self.start = start
        self.tour = [start]
        self.length = 0.0


class Graph:
    def __init__(self, num_nodes: int):
        self.num_nodes = num_nodes
        self.adjacency: Dict[int, Dict[int, float]] = defaultdict(dict)
        self.pheromones: Dict[Tuple[int, int], float] = defaultdict(float)


class AntColonyOptimizer:
    """Ant Colony Optimization for TSP and similar problems"""
    
    def __init__(self, config: Optional[ACOConfig] = None):
        self.config = config or ACOConfig()
        self.graph: Optional[Graph] = None
        self.ants: List[Ant] = []
        self.best_tour: Optional[List[int]] = None
        self.best_length = float('inf')
        self.iteration_best: List[float] = []
        self.global_best: List[float] = []
        self.stats = {'evaluations': 0, 'convergence_iteration': None}
    
    def setup(self, num_nodes: int) -> None:
        self.graph = Graph(num_nodes)
        self._initialize_pheromones()
        self._create_ants()
    
    def _initialize_pheromones(self) -> None:
        if not self.graph:
            return
        for i in range(self.graph.num_nodes):
            for j in self.graph.adjacency[i]:
                self.graph.pheromones[(i, j)] = self.config.initial_pheromone
    
    def _create_ants(self) -> None:
        self.ants = [
            Ant(i, random.randint(0, self.graph.num_nodes - 1))
            for i in range(self.config.num_ants)
        ]
    
    def set_distance_matrix(self, distances: np.ndarray) -> None:
        n = distances.shape[0]
        self.setup(n)
        for i in range(n):
            for j in range(n):
                if i != j and distances[i, j] < float('inf'):
                    self.graph.add_edge(i, j, distances[i, j])
    
    def set_positions(self, positions: List[Vector2D]) -> None:
        n = len(positions)
        self.setup(n)
        for i in range(n):
            for j in range(i + 1, n):
                dist = positions[i].distance_to(positions[j])
                self.graph.adjacency[i][j] = dist
                self.graph.adjacency[j][i] = dist
                self.graph.pheromones[(i, j)] = self.config.initial_pheromone
                self.graph.pheromones[(j, i)] = self.config.initial_pheromone
    
    def solve(self, start_node: Optional[int] = None) -> Tuple[List[int], float]:
        if not self.graph:
            raise ValueError("Graph not initialized")
        
        start_node = start_node or 0
        
        for iteration in range(self.config.num_iterations):
            for ant in self.ants:
                ant.reset(start_node)
            
            for ant in self.ants:
                self._construct_ant_solution(ant)
            
            self._update_pheromones()
            
            iteration_best = min(self.ants, key=lambda a: a.length)
            self.iteration_best.append(iteration_best.length)
            
            if iteration_best.length < self.best_length:
                self.best_length = iteration_best.length
                self.best_tour = iteration_best.tour.copy()
                self.stats['convergence_iteration'] = iteration
            
            self.global_best.append(self.best_length)
        
        return self.best_tour, self.best_length
    
    def _construct_ant_solution(self, ant: Ant) -> None:
        visited = set(ant.tour)
        
        while len(visited) < self.graph.num_nodes:
            probabilities = self._calculate_probabilities(ant.current, visited)
            if not probabilities:
                break
            next_node = self._select_node(probabilities)
            distance = self.graph.adjacency[ant.current].get(next_node, float('inf'))
            ant.visit(next_node, distance)
            visited.add(next_node)
    
    def _calculate_probabilities(
        self, current: int, visited: set
    ) -> List[Tuple[int, float]]:
        probabilities = []
        total = 0.0
        
        for neighbor in self.graph.adjacency[current]:
            if neighbor not in visited:
                pheromone = self.graph.pheromones.get((current, neighbor), 0.0)
                distance = self.graph.adjacency[current][neighbor]
                heuristic = 1.0 / distance if distance > 0 else 0.0
                prob = (pheromone ** self.config.alpha) * (heuristic ** self.config.beta)
                probabilities.append((neighbor, prob))
                total += prob
        
        if total > 0:
            probabilities = [(n, p / total) for n, p in probabilities]
        
        return probabilities
    
    def _select_node(self, probabilities: List[Tuple[int, float]]) -> int:
        if not probabilities:
            raise ValueError("No valid next node")
        r = random.random()
        cumulative = 0.0
        for node, prob in probabilities:
            cumulative += prob
            if cumulative >= r:
                return node
        return probabilities[-1][0]
    
    def _update_pheromones(self) -> None:
        for key in self.graph.pheromones:
            self.graph.pheromones[key] *= (1 - self.config.rho)
            self.graph.pheromones[key] = max(
                self.config.min_pheromone,
                min(self.config.max_pheromone, self.graph.pheromones[key])
            )
        
        for ant in self.ants:
            if ant.length > 0:
                deposit = self.config.Q / ant.length
                for i in range(len(ant.tour) - 1):
                    from_node, to_node = ant.tour[i], ant.tour[i + 1]
                    key = (min(from_node, to_node), max(from_node, to_node))
                    self.graph.pheromones[key] += deposit
    
    def local_search(self, tour: List[int]) -> List[int]:
        if len(tour) < 4:
            return tour
        improved = True
        best_tour = tour.copy()
        while improved:
            improved = False
            for i in range(1, len(best_tour) - 2):
                for j in range(i + 1, len(best_tour)):
                    if j - i == 1:
                        continue
                    new_tour = best_tour[:i] + best_tour[i:j][::-1] + best_tour[j:]
                    if self._tour_length(new_tour) < self._tour_length(best_tour):
                        best_tour = new_tour
                        improved = True
        return best_tour
    
    def _tour_length(self, tour: List[int]) -> float:
        length = 0.0
        for i in range(len(tour) - 1):
            length += self.graph.adjacency[tour[i]].get(tour[i + 1], 0)
        return length
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            **self.stats,
            'best_length': self.best_length,
        }
    
    def visualize_convergence(self) -> str:
        if not self.iteration_best:
            return "No data"
        max_iter = len(self.iteration_best)
        max_len = max(self.iteration_best)
        min_len = min(self.iteration_best)
        lines = ["ACO Convergence:", "-" * 50]
        num_bars = 50
        for i, length in enumerate(self.iteration_best[::max(1, max_iter // num_bars)]):
            normalized = (length - min_len) / (max_len - min_len + 1e-10)
            bar_length = int((1 - normalized) * num_bars)
            lines.append(f"{i:4d} |{'█' * bar_length}{' ' * (num_bars - bar_length)}| {length:.2f}")
        return "\n".join(lines)


# Add missing method to Graph class
Graph.add_edge = lambda self, i, j, dist, bidir=True: (
    self.adjacency[i].update({j: dist}) or
    (self.adjacency[j].update({i: dist}) if bidir else None)
)
