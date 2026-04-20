"""
Medusa - Swarm Intelligence with Emergent Computation
Tests
"""

import pytest
import numpy as np

from medusa.core.agent import Agent
from medusa.core.swarm import Swarm, SwarmConfig
from medusa.core.environment import Environment, PheromoneField, SpatialHash
from medusa.core.types import Vector2D, AgentType, PheromoneType, Task
from medusa.algorithms.aco import AntColonyOptimizer, ACOConfig
from medusa.algorithms.pso import ParticleSwarmOptimizer, PSOConfig
from medusa.algorithms.flocking import FlockingAlgorithm, FlockingConfig
from medusa.algorithms.cellular import CellularAutomata, CAConfig
from medusa.algorithms.task_allocation import TaskAllocator, TaskAllocatorConfig


class TestVector2D:
    """Test Vector2D class"""
    
    def test_create(self):
        v = Vector2D(1.0, 2.0)
        assert v.x == 1.0
        assert v.y == 2.0
    
    def test_add(self):
        v1 = Vector2D(1.0, 2.0)
        v2 = Vector2D(3.0, 4.0)
        v3 = v1 + v2
        assert v3.x == 4.0
        assert v3.y == 6.0
    
    def test_subtract(self):
        v1 = Vector2D(3.0, 4.0)
        v2 = Vector2D(1.0, 2.0)
        v3 = v1 - v2
        assert v3.x == 2.0
        assert v3.y == 2.0
    
    def test_multiply(self):
        v = Vector2D(2.0, 3.0)
        v2 = v * 2.0
        assert v2.x == 4.0
        assert v2.y == 6.0
    
    def test_magnitude(self):
        v = Vector2D(3.0, 4.0)
        assert abs(v.magnitude() - 5.0) < 1e-10
    
    def test_normalize(self):
        v = Vector2D(3.0, 4.0)
        n = v.normalize()
        assert abs(n.magnitude() - 1.0) < 1e-10
    
    def test_distance(self):
        v1 = Vector2D(0.0, 0.0)
        v2 = Vector2D(3.0, 4.0)
        assert abs(v1.distance_to(v2) - 5.0) < 1e-10


class TestAgent:
    """Test Agent class"""
    
    def test_create(self):
        pos = Vector2D(100.0, 100.0)
        agent = Agent(pos)
        assert agent.position.x == 100.0
        assert agent.position.y == 100.0
        assert agent.id >= 0
    
    def test_update(self):
        pos = Vector2D(100.0, 100.0)
        agent = Agent(pos, speed=2.0)
        env = Environment(bounds=(0, 200, 0, 200))
        
        initial_pos = agent.position.copy()
        agent.update(env)
        
        # Position should have changed
        assert agent.position.x != initial_pos.x or agent.position.y != initial_pos.y


class TestSwarm:
    """Test Swarm class"""
    
    def test_create(self):
        config = SwarmConfig(num_agents=10)
        swarm = Swarm(config)
        assert len(swarm.agents) == 0
    
    def test_initialize_agents(self):
        config = SwarmConfig(num_agents=50)
        swarm = Swarm(config)
        env = Environment(bounds=(0, 1000, 0, 1000))
        
        swarm.initialize_agents(env, lambda p: Agent(p))
        assert len(swarm.agents) == 50


class TestEnvironment:
    """Test Environment class"""
    
    def test_create(self):
        env = Environment(bounds=(0, 100, 0, 100))
        assert env.bounds == (0, 100, 0, 100)
        assert env.iteration == 0
    
    def test_add_agent(self):
        env = Environment()
        agent = Agent(Vector2D(100, 100))
        env.add_agent(agent)
        assert len(env.agents) == 1
    
    def test_add_resource(self):
        env = Environment()
        env.add_resource(Vector2D(50, 50), 100.0)
        assert len(env.resources) == 1


class TestPheromoneField:
    """Test PheromoneField class"""
    
    def test_create(self):
        pf = PheromoneField()
        assert pf.diffusion_rate == 0.1
        assert pf.evaporation_rate == 0.01
    
    def test_deposit(self):
        pf = PheromoneField()
        pf.initialize_grid((0, 100, 0, 100))
        pf.deposit(Vector2D(50, 50), PheromoneType.FOOD, 1.0)
        
        assert pf.total_deposits == 1
        assert len(pf.pheromones[PheromoneType.FOOD]) == 1


class TestSpatialHash:
    """Test SpatialHash class"""
    
    def test_create(self):
        sh = SpatialHash(cell_size=10.0)
        assert sh.cell_size == 10.0
    
    def test_insert_and_query(self):
        sh = SpatialHash(cell_size=10.0)
        sh.insert(0, Vector2D(15.0, 15.0))
        sh.insert(1, Vector2D(25.0, 25.0))
        
        nearby = sh.get_nearby(Vector2D(15.0, 15.0), 20.0)
        assert 0 in nearby


class TestACO:
    """Test Ant Colony Optimization"""
    
    def test_create(self):
        aco = AntColonyOptimizer(ACOConfig(num_ants=10))
        assert aco.config.num_ants == 10
    
    def test_tsp_solution(self):
        # Create simple TSP problem
        distances = np.array([
            [0, 10, 15, 20],
            [10, 0, 35, 25],
            [15, 35, 0, 30],
            [20, 25, 30, 0]
        ])
        
        aco = AntColonyOptimizer(ACOConfig(num_ants=5, num_iterations=10))
        aco.set_distance_matrix(distances)
        
        tour, length = aco.solve()
        assert tour is not None
        assert len(tour) == 4


class TestPSO:
    """Test Particle Swarm Optimization"""
    
    def test_create(self):
        pso = ParticleSwarmOptimizer(PSOConfig(num_particles=10))
        assert pso.config.num_particles == 10
    
    def test_optimize(self):
        def sphere(x):
            return np.sum(x ** 2)
        
        pso = ParticleSwarmOptimizer(PSOConfig(num_particles=20, num_iterations=10))
        pso.setup(dimension=5)
        
        best_pos, best_fitness = pso.optimize(sphere)
        assert best_pos is not None
        assert best_fitness < 100  # Should converge close to 0


class TestFlocking:
    """Test Flocking Algorithm"""
    
    def test_create(self):
        flock = FlockingAlgorithm(FlockingConfig(num_agents=20))
        assert flock.config.num_agents == 20
    
    def test_initialization(self):
        flock = FlockingAlgorithm(FlockingConfig(num_agents=30))
        flock.initialize()
        assert len(flock.boids) == 30
    
    def test_update(self):
        flock = FlockingAlgorithm(FlockingConfig(num_agents=20))
        flock.initialize()
        
        initial_pos = flock.boids[0].position.copy()
        flock.update()
        
        # Position should change
        pos = flock.boids[0].position
        assert pos.x != initial_pos.x or pos.y != initial_pos.y


class TestCellularAutomata:
    """Test Cellular Automata"""
    
    def test_create(self):
        ca = CellularAutomata(CAConfig(width=50, height=50))
        assert ca.width == 50
        assert ca.height == 50
    
    def test_update(self):
        ca = CellularAutomata(CAConfig(width=20, height=20, initial_density=0.2))
        ca.update()
        assert ca.current is not None


class TestTaskAllocator:
    """Test Task Allocation"""
    
    def test_create(self):
        allocator = TaskAllocator(TaskAllocatorConfig())
        assert allocator.config.strategy is not None
    
    def test_register_agent(self):
        allocator = TaskAllocator()
        agent = Agent(Vector2D(100, 100))
        allocator.register_agent(agent)
        assert len(allocator.agents) == 1
    
    def test_add_task(self):
        allocator = TaskAllocator()
        task = Task(task_id="test_task", position=Vector2D(50, 50))
        allocator.add_task(task)
        assert "test_task" in allocator.tasks


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
