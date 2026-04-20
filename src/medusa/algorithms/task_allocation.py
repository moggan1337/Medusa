"""Task Allocation"""
import numpy as np
import random
from typing import List, Optional, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum, auto

from medusa.core.types import Vector2D, Task, AgentType


class AllocationStrategy(Enum):
    MARKET_BASED = auto()
    THRESHOLD = auto()
    BEHAVIORAL = auto()


@dataclass
class TaskAllocatorConfig:
    strategy: AllocationStrategy = AllocationStrategy.MARKET_BASED
    num_auctions: int = 10
    auction_duration: int = 50
    reserve_price: float = 0.0
    initial_threshold: float = 0.5
    threshold_adaptation_rate: float = 0.1
    enable_reallocation: bool = True


@dataclass
class AgentCapabilities:
    speed: float = 1.0
    strength: float = 1.0
    intelligence: float = 1.0
    endurance: float = 1.0
    specialization: AgentType = AgentType.WORKER


@dataclass
class Auction:
    auction_id: str
    task: Task
    bidders: Dict[int, float] = field(default_factory=dict)
    winner_id: Optional[int] = None
    winning_bid: float = 0.0
    
    def submit_bid(self, agent_id: int, bid: float) -> None:
        self.bidders[agent_id] = bid
    
    def close(self) -> Optional[int]:
        if not self.bidders:
            return None
        self.winner_id = max(self.bidders.items(), key=lambda x: x[1])[0]
        self.winning_bid = self.bidders[self.winner_id]
        return self.winner_id


class TaskAllocator:
    """Multi-strategy task allocation"""
    
    def __init__(self, config: Optional[TaskAllocatorConfig] = None):
        self.config = config or TaskAllocatorConfig()
        self.agents: Dict[int, Any] = {}
        self.agent_capabilities: Dict[int, AgentCapabilities] = {}
        self.tasks: Dict[str, Task] = {}
        self.assignments: Dict[str, int] = {}
        self.agent_tasks: Dict[int, List[str]] = {}
        self.thresholds: Dict[int, float] = {}
        self.active_auctions: Dict[str, Auction] = {}
        self.auction_history: List[Auction] = []
        self.stats = {
            'tasks_allocated': 0,
            'tasks_completed': 0,
            'failed_allocations': 0,
            'reallocations': 0
        }
    
    def register_agent(self, agent: Any, capabilities: Optional[AgentCapabilities] = None) -> None:
        self.agents[agent.id] = agent
        self.agent_tasks[agent.id] = []
        if capabilities is None:
            capabilities = AgentCapabilities()
        self.agent_capabilities[agent.id] = capabilities
        self.thresholds[agent.id] = self.config.initial_threshold
    
    def unregister_agent(self, agent_id: int) -> None:
        if agent_id in self.agents:
            del self.agents[agent_id]
            for task_id in self.agent_tasks.get(agent_id, []):
                self._release_task(task_id)
                self.stats['reallocations'] += 1
            del self.agent_tasks[agent_id]
            if agent_id in self.agent_capabilities:
                del self.agent_capabilities[agent_id]
            if agent_id in self.thresholds:
                del self.thresholds[agent_id]
    
    def add_task(self, task: Task) -> None:
        self.tasks[task.task_id] = task
        if self.config.strategy == AllocationStrategy.MARKET_BASED:
            self._start_auction(task)
    
    def remove_task(self, task_id: str) -> None:
        if task_id in self.tasks:
            if task_id in self.assignments:
                self._release_task(task_id)
            del self.tasks[task_id]
    
    def update(self, iteration: int) -> None:
        if self.config.strategy == AllocationStrategy.MARKET_BASED:
            self._update_auctions(iteration)
        self._check_reallocation()
        self._adapt_thresholds()
    
    def _start_auction(self, task: Task) -> None:
        auction = Auction(
            auction_id=f"auction_{task.task_id}_{len(self.auction_history)}",
            task=task
        )
        self.active_auctions[task.task_id] = auction
    
    def _update_auctions(self, iteration: int) -> None:
        completed_auctions = []
        
        for task_id, auction in self.active_auctions.items():
            for agent_id, agent in self.agents.items():
                if agent_id not in auction.bidders:
                    bid = self._calculate_bid(agent, auction.task)
                    if bid > self.config.reserve_price:
                        auction.submit_bid(agent_id, bid)
            
            winner = auction.close()
            if winner is not None:
                self._allocate_task(auction.task.task_id, winner)
            else:
                self.stats['failed_allocations'] += 1
            
            completed_auctions.append(task_id)
            self.auction_history.append(auction)
        
        for task_id in completed_auctions:
            del self.active_auctions[task_id]
    
    def _calculate_bid(self, agent: Any, task: Task) -> float:
        capabilities = self.agent_capabilities.get(agent.id, AgentCapabilities())
        distance = agent.position.distance_to(task.position)
        distance_score = 1.0 / (distance + 1)
        energy_score = agent.state.energy / 100.0
        capability_score = (capabilities.speed + capabilities.strength + capabilities.endurance) / 3.0
        priority_score = task.priority
        bid = (
            distance_score * 0.3 +
            energy_score * 0.4 +
            capability_score * 0.3 +
            priority_score * 0.2
        )
        return bid
    
    def _allocate_task(self, task_id: str, agent_id: int) -> bool:
        if task_id not in self.tasks or agent_id not in self.agents:
            return False
        task = self.tasks[task_id]
        if len(self.agent_tasks[agent_id]) >= task.required_agents:
            return False
        self.assignments[task_id] = agent_id
        self.agent_tasks[agent_id].append(task_id)
        self.agents[agent_id].state.task_id = task_id
        self.stats['tasks_allocated'] += 1
        return True
    
    def _release_task(self, task_id: str) -> None:
        if task_id in self.assignments:
            agent_id = self.assignments[task_id]
            if agent_id in self.agent_tasks:
                try:
                    self.agent_tasks[agent_id].remove(task_id)
                except ValueError:
                    pass
            if agent_id in self.agents:
                self.agents[agent_id].state.task_id = None
            del self.assignments[task_id]
    
    def _check_reallocation(self) -> None:
        for task_id, agent_id in list(self.assignments.items()):
            agent = self.agents.get(agent_id)
            if agent is None:
                self._release_task(task_id)
                self.stats['reallocations'] += 1
                continue
            if agent.state.energy < 30:
                self._release_task(task_id)
                self.stats['reallocations'] += 1
    
    def _adapt_thresholds(self) -> None:
        for agent_id in self.agents:
            if len(self.agent_tasks[agent_id]) > 2:
                self.thresholds[agent_id] += self.config.threshold_adaptation_rate
            elif len(self.agent_tasks[agent_id]) == 0:
                self.thresholds[agent_id] -= self.config.threshold_adaptation_rate * 0.5
            self.thresholds[agent_id] = max(0.1, min(1.0, self.thresholds[agent_id]))
    
    def get_statistics(self) -> Dict[str, Any]:
        active_tasks = sum(1 for t in self.tasks.values() if not t.completed)
        busy_agents = sum(1 for tasks in self.agent_tasks.values() if tasks)
        return {
            **self.stats,
            'total_tasks': len(self.tasks),
            'active_tasks': active_tasks,
            'registered_agents': len(self.agents),
            'busy_agents': busy_agents,
            'free_agents': len(self.agents) - busy_agents,
        }


def generate_random_tasks(
    num_tasks: int,
    bounds: Tuple[float, float, float, float],
    priority_range: Tuple[float, float] = (0.5, 1.0)
) -> List[Task]:
    tasks = []
    for i in range(num_tasks):
        x = random.uniform(bounds[0], bounds[1])
        y = random.uniform(bounds[2], bounds[3])
        task = Task(
            task_id=f"task_{i}",
            position=Vector2D(x, y),
            priority=random.uniform(*priority_range),
            difficulty=random.uniform(0.5, 1.5),
            required_agents=random.randint(1, 3)
        )
        tasks.append(task)
    return tasks
