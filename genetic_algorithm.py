"""
Genetic Algorithm (GA) for Optimization Problems
Application: Solar Panel Tilt and Azimuth Angle Optimization for Maximum Daily Power Output
"""

import math
import random


# Step 1: Define the Problem
def solar_power_output(tilt: float, azimuth: float) -> float:
    """
    Estimate daily solar power output (in kWh/m^2) for a solar panel.
    - tilt: panel tilt angle in degrees [0, 90]
    - azimuth: orientation offset from due south in degrees [-90, 90]
    Optimal conditions for a mid-latitude site are around tilt=32 deg, azimuth=0 deg,
    with minor local ripples simulating shading/atmospheric effects.
    """
    tilt_term = math.exp(-((tilt - 32.0) ** 2) / (2 * 18.0 ** 2))
    azimuth_term = math.exp(-((azimuth - 0.0) ** 2) / (2 * 35.0 ** 2))
    ripple = 0.08 * math.cos(0.35 * tilt) * math.cos(0.2 * azimuth)
    return 6.5 * tilt_term * azimuth_term + ripple


# Step 2: Initialize Parameters
POPULATION_SIZE = 40
MUTATION_RATE = 0.15
CROSSOVER_RATE = 0.80
NUM_GENERATIONS = 60
TILT_BOUNDS = (0.0, 90.0)
AZIMUTH_BOUNDS = (-90.0, 90.0)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# Step 3: Create Initial Population
def create_initial_population(size: int) -> list[tuple[float, float]]:
    return [
        (random.uniform(*TILT_BOUNDS), random.uniform(*AZIMUTH_BOUNDS))
        for _ in range(size)
    ]


# Step 4: Evaluate Fitness
def evaluate_fitness(population: list[tuple[float, float]]) -> list[float]:
    return [solar_power_output(tilt, azimuth) for tilt, azimuth in population]


# Step 5: Selection (Tournament Selection)
def select_parent(
    population: list[tuple[float, float]], fitnesses: list[float], k: int = 3
) -> tuple[float, float]:
    candidates = random.sample(list(zip(population, fitnesses)), k)
    return max(candidates, key=lambda item: item[1])[0]


# Step 6: Crossover (Arithmetic / Blend Crossover)
def crossover(
    parent1: tuple[float, float], parent2: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    if random.random() > CROSSOVER_RATE:
        return parent1, parent2
    alpha = random.random()
    child1 = (
        alpha * parent1[0] + (1 - alpha) * parent2[0],
        alpha * parent1[1] + (1 - alpha) * parent2[1],
    )
    child2 = (
        (1 - alpha) * parent1[0] + alpha * parent2[0],
        (1 - alpha) * parent1[1] + alpha * parent2[1],
    )
    return child1, child2


# Step 7: Mutation (Gaussian Perturbation)
def mutate(individual: tuple[float, float]) -> tuple[float, float]:
    tilt, azimuth = individual
    if random.random() < MUTATION_RATE:
        tilt = clamp(tilt + random.gauss(0, 5.0), *TILT_BOUNDS)
    if random.random() < MUTATION_RATE:
        azimuth = clamp(azimuth + random.gauss(0, 8.0), *AZIMUTH_BOUNDS)
    return (tilt, azimuth)


def run_genetic_algorithm() -> None:
    print("Student Name: Aniketan Vijapur | USN: 1BM25CS412")
    random.seed(42)
    population = create_initial_population(POPULATION_SIZE)

    best_solution = None
    best_fitness = float("-inf")

    # Step 8: Iteration
    for generation in range(1, NUM_GENERATIONS + 1):
        fitnesses = evaluate_fitness(population)

        for ind, fit in zip(population, fitnesses):
            if fit > best_fitness:
                best_fitness = fit
                best_solution = ind

        new_population: list[tuple[float, float]] = []
        # Elitism: preserve the best individual found so far
        if best_solution is not None:
            new_population.append(best_solution)

        while len(new_population) < POPULATION_SIZE:
            p1 = select_parent(population, fitnesses)
            p2 = select_parent(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            new_population.append(mutate(c1))
            if len(new_population) < POPULATION_SIZE:
                new_population.append(mutate(c2))

        population = new_population

        if generation % 15 == 0 or generation == 1:
            print(
                f"Generation {generation:3d} | Best Power: {best_fitness:.4f} kWh/m^2 "
                f"| Tilt: {best_solution[0]:.2f} deg, Azimuth: {best_solution[1]:.2f} deg"
            )

    # Step 9: Output the Best Solution
    print("\n--- Genetic Algorithm Final Result ---")
    print(f"Optimal Panel Tilt    : {best_solution[0]:.2f} degrees")
    print(f"Optimal Panel Azimuth : {best_solution[1]:.2f} degrees")
    print(f"Maximum Daily Output  : {best_fitness:.4f} kWh/m^2")


if __name__ == "__main__":
    run_genetic_algorithm()
