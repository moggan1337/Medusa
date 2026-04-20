"""Visualization tools"""
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Dict, Any, Tuple
from matplotlib.patches import Circle

from medusa.core.agent import Agent


class SwarmPlotter:
    """Visualization tool for swarm simulations"""
    def __init__(
        self,
        bounds: Tuple[float, float, float, float] = (0, 1000, 0, 1000),
        figsize: Tuple[int, int] = (12, 10),
        dpi: int = 100
    ):
        self.bounds = bounds
        self.figsize = figsize
        self.dpi = dpi
        self.fig = None
        self.ax = None
        self.scatter_agents = None
    
    def initialize(self) -> None:
        self.fig, self.ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        self.ax.set_xlim(self.bounds[0], self.bounds[1])
        self.ax.set_ylim(self.bounds[2], self.bounds[3])
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_title('Medusa Swarm Intelligence')
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
    
    def plot_agents(
        self,
        agents: Dict[int, Agent],
        show_velocity: bool = True,
        color_by: str = 'type',
        ax: Optional[plt.Axes] = None
    ) -> None:
        if ax is None:
            ax = self.ax
        positions = np.array([[a.position.x, a.position.y] for a in agents.values()])
        if len(positions) == 0:
            return
        if color_by == 'type':
            colors = [hash(a.agent_type.name) % 256 for a in agents.values()]
        elif color_by == 'energy':
            colors = [a.state.energy for a in agents.values()]
        else:
            colors = 'blue'
        if self.scatter_agents is None:
            self.scatter_agents = ax.scatter(
                positions[:, 0], positions[:, 1],
                c=colors, cmap='viridis',
                s=20, alpha=0.8, edgecolors='white', linewidths=0.5
            )
        else:
            self.scatter_agents.set_offsets(positions)
            self.scatter_agents.set_array(np.array(colors))
    
    def plot_environment(
        self,
        environment: 'Environment',
        show_resources: bool = True,
        ax: Optional[plt.Axes] = None
    ) -> None:
        if ax is None:
            ax = self.ax
        if show_resources and environment.resources:
            resources = np.array([[r[0].x, r[0].y, r[1]] for r in environment.resources])
            ax.scatter(
                resources[:, 0], resources[:, 1],
                c='green', s=resources[:, 2],
                marker='*', alpha=0.7, label='Resources'
            )
    
    def save_frame(self, filepath: str) -> None:
        from pathlib import Path
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
    
    def show(self) -> None:
        plt.show()
    
    def close(self) -> None:
        plt.close(self.fig)
