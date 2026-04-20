"""Tests for Medusa"""
import pytest
import numpy as np

from medusa.core.types import Vector2D, AgentType, PheromoneType, AgentState, Task
from medusa.core.agent import Agent
from medusa.core.swarm import Swarm, SwarmConfig
from medusa.core.environment import Environment, PheromoneField, SpatialHash


class TestVector2D:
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
    def test_create(self):
        pos = Vector2D(100.0, 100.0)
        agent = Agent(pos)
        assert agent.position.x == 100.0
        assert agent.position.y == 100.0
    
    def test_update(self):
        pos = Vector2D(100.0, 100.0)
        agent = Agent(pos, speed=2.0)
        env = Environment(bounds=(0, 200, 0, 200))
        initial_pos = agent.position.copy()
        agent.update(env)
        assert agent.position.x != initial_pos.x or agent.position.y != initial_pos.y


class TestSwarm:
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
    def test_create(self):
        pf = PheromoneField()
        assert pf.diffusion_rate == 0.1
        assert pf.evaporation_rate == 0.01


class TestSpatialHash:
    def test_create(self):
        sh = SpatialHash(cell_size=10.0)
        assert sh.cell_size == 10.0
    
    def test_insert_and_query(self):
        sh = SpatialHash(cell_size=10.0)
        sh.insert(0, Vector2D(15.0, 15.0))
        sh.insert(1, Vector2D(25.0, 25.0))
        nearby = sh.get_nearby(Vector2D(15.0, 15.0), 20.0)
        assert 0 in nearby


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
