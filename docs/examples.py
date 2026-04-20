"""Examples for Medusa"""
from medusa.core.simulation import Simulation, SimulationConfig
from medusa.core.agent import Agent
from medusa.core.types import Vector2D
from medusa.algorithms.aco import AntColonyOptimizer, ACOConfig
from medusa.algorithms.pso import ParticleSwarmOptimizer, PSOConfig
from medusa.algorithms.flocking import FlockingAlgorithm, FlockingConfig


def example_basic_simulation():
    """Basic swarm simulation"""
    print("Running basic simulation example...")
    
    config = SimulationConfig(
        num_agents=100,
        max_iterations=200,
        bounds=(0, 800, 0, 600),
        enable_pheromones=True,
        enable_resources=True,
        num_resources=20
    )
    
    sim = Simulation(config)
    sim.initialize()
    results = sim.run()
    
    print(f"Simulation completed!")
    print(f"Final fitness: {results['final_metrics']['fitness']:.4f}")
    
    return results


def example_ant_colony():
    """Ant Colony Optimization"""
    print("\nRunning ACO example...")
    
    positions = [Vector2D.random() * 1000 for _ in range(20)]
    
    aco = AntColonyOptimizer(ACOConfig(num_ants=30, num_iterations=100))
    aco.set_positions(positions)
    tour, length = aco.solve()
    
    print(f"Best tour length: {length:.2f}")
    print(aco.visualize_convergence())
    
    return tour, length


def example_particle_swarm():
    """Particle Swarm Optimization"""
    print("\nRunning PSO example...")
    
    def objective(x):
        return np.sum(x ** 2)
    
    pso = ParticleSwarmOptimizer(PSOConfig(num_particles=30, num_iterations=50))
    pso.setup(dimension=5)
    best_pos, best_fitness = pso.optimize(objective)
    
    print(f"Best fitness: {best_fitness:.6f}")
    
    return best_pos, best_fitness


def example_flocking():
    """Flocking behavior"""
    print("\nRunning flocking example...")
    
    flock = FlockingAlgorithm(FlockingConfig(
        num_agents=100,
        bounds=(0, 800, 0, 600)
    ))
    flock.initialize()
    
    for _ in range(50):
        flock.update()
    
    print(f"Final stats: {flock.get_statistics()}")
    
    return flock


def run_all_examples():
    """Run all examples"""
    print("=" * 60)
    print("MEDUSA EXAMPLES")
    print("=" * 60)
    
    example_basic_simulation()
    example_ant_colony()
    example_particle_swarm()
    example_flocking()
    
    print("\n" + "=" * 60)
    print("ALL EXAMPLES COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    import numpy as np
    run_all_examples()
