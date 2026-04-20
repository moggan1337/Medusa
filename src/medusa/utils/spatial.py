"""Spatial data structures"""
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from collections import defaultdict


class SpatialIndex:
    """Spatial hash for efficient neighbor queries"""
    def __init__(self, cell_size: float = 10.0):
        self.cell_size = cell_size
        self.cells: Dict[Tuple[int, int], List[Any]] = defaultdict(list)
        self.item_positions: Dict[int, Tuple[float, float]] = {}
    
    def _get_cell(self, x: float, y: float) -> Tuple[int, int]:
        return (int(x / self.cell_size), int(y / self.cell_size))
    
    def insert(self, item_id: int, x: float, y: float) -> None:
        cell = self._get_cell(x, y)
        self.cells[cell].append(item_id)
        self.item_positions[item_id] = (x, y)
    
    def remove(self, item_id: int) -> None:
        if item_id in self.item_positions:
            x, y = self.item_positions[item_id]
            cell = self._get_cell(x, y)
            if cell in self.cells and item_id in self.cells[cell]:
                self.cells[cell].remove(item_id)
            del self.item_positions[item_id]
    
    def query_radius(self, x: float, y: float, radius: float) -> List[int]:
        results = []
        cell_radius = int(radius / self.cell_size) + 1
        center_cell = self._get_cell(x, y)
        for dx in range(-cell_radius, cell_radius + 1):
            for dy in range(-cell_radius, cell_radius + 1):
                cell = (center_cell[0] + dx, center_cell[1] + dy)
                for item_id in self.cells.get(cell, []):
                    item_x, item_y = self.item_positions[item_id]
                    dist = np.sqrt((item_x - x)**2 + (item_y - y)**2)
                    if dist <= radius:
                        results.append(item_id)
        return results


class KDTree:
    """K-dimensional tree"""
    class Node:
        def __init__(self, point: np.ndarray, id: int):
            self.point = point
            self.id = id
            self.left: Optional['KDTree.Node'] = None
            self.right: Optional['KDTree.Node'] = None
    
    def __init__(self, points: Optional[np.ndarray] = None, ids: Optional[List[int]] = None):
        self.root: Optional[KDTree.Node] = None
        if points is not None:
            self.build(points, ids)
    
    def build(self, points: np.ndarray, ids: Optional[List[int]] = None) -> None:
        n = len(points)
        if ids is None:
            ids = list(range(n))
        self.root = self._build_recursive(points, ids, 0)
    
    def _build_recursive(
        self,
        points: np.ndarray,
        ids: List[int],
        depth: int
    ) -> Optional[Node]:
        if not ids:
            return None
        k = points.shape[1]
        axis = depth % k
        ids.sort(key=lambda i: points[i, axis])
        mid = len(ids) // 2
        node = KDTree.Node(points[ids[mid]], ids[mid])
        node.left = self._build_recursive(points, ids[:mid], depth + 1)
        node.right = self._build_recursive(points, ids[mid + 1:], depth + 1)
        return node
