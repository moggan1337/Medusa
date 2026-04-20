"""Benchmarks for Medusa"""
import time
import numpy as np

from medusa.core.swarm import Swarm, SwarmConfig
from medusa.core.environment import Environment
from medusa.core.agent import Agent
from medusa.core.types import Vector2D
from medusa.algorithms.aco import AntColonyOptimizer, ACOConfig
from medusa.algorithms.pso import ParticleSwarmOptimizer, PSOConfig
from medusa.algorithms.flocking import FlockingAlgorithm, FlockingConfig


def benchmark_swarm_scaling():
    """Benchmark swarm performance with scaling agent counts"""
    print("\n--- Swarm Scaling ---")
    agent_counts = [10, 50, 100, 200, 500, 1000]
    
    for num_agents in agent_counts:
        config = SwarmConfig(num_agents=num_agents, bounds=(0, 1000, 0, 1000))
        swarm = Swarm(config)
        env = Environment(bounds=(0, 1000, 0, 1000))
        swarm.initialize_agents(env, lambda p: Agent(p))
        
        iterations = 50
        start = time.perf_counter()
        
        for _ in range(iterations):
            swarm.update(env, 1.0)
        
        duration = time.perf_counter() - start
        
        print(f"Agents: {num_agents:4d} | Time/iter: {duration/iterations*1000:.3f}ms | "
              f"IPS: {iterations/duration:.1f}")


def benchmark_aco():
    """Benchmark ACO"""
    print("\n--- ACO Benchmark ---")
    positions = [Vector2D.random() * 1000 for _ in range(30)]
    
    aco = AntColonyOptimizer(ACOConfig(num_ants=30, num_iterations=50))
    aco.set_positions(positions)
    
    start = time.perf_counter()
    tour, length = aco.solve()
    duration = time.perf_counter() - start
    
    print(f"TSP (30 cities) | Time: {duration:.3f}s | Best length: {length:.2f}")


def benchmark_pso():
    """Benchmark PSO"""
    print("\n--- PSO Benchmark ---")
    
    def sphere(x):
        return np.sum(x ** 2)
    
    pso = ParticleSwarmOptimizer(PSOConfig(num_particles=30, num_iterations=50))
    pso.setup(dimension=10)
    
    start = time.perf_counter()
    best_pos, best_fitness = pso.optimize(sphere)
    duration = time.perf_counter() - start
    
    print(f"PSO (10D) | Time: {duration:.3f}s | Best fitness: {best_fitness:.6f}")


def benchmark_flocking():
    """Benchmark flocking"""
    print("\n--- Flocking Benchmark ---")
    counts = [50, 100, 200, 500, 1000]
    
    for count in counts:
        flock = FlockingAlgorithm(FlockingConfig(num_agents=count))
        flock.initialize()
        
        frames = 50
        start = time.perf_counter()
        
        for _ in range(frames):
            flock.update()
        
        duration = time.perf_counter() - start
        
        print(f"Boids: {count:4d} | Time/frame: {duration/frames*1000:.3f}ms | "
              f"FPS: {frames/duration:.1f}")


def run_all_benchmarks():
    """Run all benchmarks"""
    print("=" * 60)
    print("MEDUSA BENCHMARK SUITE")
    print("=" * 60)
    
    benchmark_swarm_scaling()
    benchmark_aco()
    benchmark_pso()
    benchmark_flocking()
    
    print("\n" + "=" * 60)
    print("Benchmarks complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_benchmarks()
