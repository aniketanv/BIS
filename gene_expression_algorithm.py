"""
Optimization via Gene Expression Algorithm (GEA)
Application: Precision Agriculture - Optimizing Irrigation Water and Nitrogen Fertilizer Dosage for Maximum Crop Yield
"""

import math
import random


# Step 1: Define the Problem
def crop_yield(water_mm: float, nitrogen_kg: float) -> float:
    """
    Estimate wheat crop yield (tons/hectare) as a function of seasonal irrigation
    and nitrogen fertilizer dosage.
    - water_mm: irrigation water in mm [100, 700]
    - nitrogen_kg: nitrogen fertilizer in kg/hectare [20, 220]
    Excess water or nitrogen causes leaching/lodging losses.
    """
    water_factor = math.exp(-((water_mm - 430.0) ** 2) / (2 * 110.0 ** 2))
    nitrogen_factor = math.exp(-((nitrogen_kg - 135.0) ** 2) / (2 * 45.0 ** 2))
    synergy = 0.3 * math.sin((water_mm - 400.0) / 80.0) * math.cos((nitrogen_kg - 130.0) / 40.0)
    return 8.5 * water_factor * nitrogen_factor + synergy


# Step 2: Initialize Parameters
POPULATION_SIZE = 40
NUM_GENES = 16         # 8 binary codons for water + 8 binary codons for nitrogen
MUTATION_RATE = 0.05
CROSSOVER_RATE = 0.85
NUM_GENERATIONS = 60
WATER_BOUNDS = (100.0, 700.0)
NITROGEN_BOUNDS = (20.0, 220.0)


# Step 3: Initialize Population (random genetic sequences)
def create_population(size: int, num_genes: int) -> list[list[int]]:
    return [[random.randint(0, 1) for _ in range(num_genes)] for _ in range(size)]


# Step 8: Gene Expression (translate genetic sequence into functional solution)
def express_genes(sequence: list[int]) -> tuple[float, float]:
    """
    Translate a binary genetic sequence into functional (water_mm, nitrogen_kg) values.
    First half encodes irrigation water; second half encodes nitrogen dosage.
    """
    half = len(sequence) // 2
    max_int = (1 << half) - 1

    water_bits = sequence[:half]
    nitrogen_bits = sequence[half:]

    water_code = sum(bit << (half - 1 - idx) for idx, bit in enumerate(water_bits))
    nitrogen_code = sum(bit << (half - 1 - idx) for idx, bit in enumerate(nitrogen_bits))

    water_mm = WATER_BOUNDS[0] + (water_code / max_int) * (WATER_BOUNDS[1] - WATER_BOUNDS[0])
    nitrogen_kg = NITROGEN_BOUNDS[0] + (nitrogen_code / max_int) * (
        NITROGEN_BOUNDS[1] - NITROGEN_BOUNDS[0]
    )
    return water_mm, nitrogen_kg


# Step 4: Evaluate Fitness
def evaluate_population(population: list[list[int]]) -> list[float]:
    fitnesses = []
    for seq in population:
        water, nitrogen = express_genes(seq)
        fitnesses.append(crop_yield(water, nitrogen))
    return fitnesses


# Step 5: Selection (Tournament Selection)
def select_sequence(population: list[list[int]], fitnesses: list[float], k: int = 3) -> list[int]:
    candidates = random.sample(list(zip(population, fitnesses)), k)
    return max(candidates, key=lambda item: item[1])[0][:]


# Step 6: Crossover (Single-Point Crossover)
def crossover(seq1: list[int], seq2: list[int]) -> tuple[list[int], list[int]]:
    if random.random() > CROSSOVER_RATE:
        return seq1[:], seq2[:]
    point = random.randint(1, len(seq1) - 1)
    return seq1[:point] + seq2[point:], seq2[:point] + seq1[point:]


# Step 7: Mutation (Bit-Flip Mutation)
def mutate(seq: list[int]) -> list[int]:
    return [1 - gene if random.random() < MUTATION_RATE else gene for gene in seq]


def run_gene_expression_algorithm() -> None:
    print("Student Name: Aniketan Vijapur | USN: 1BM25CS412")
    random.seed(42)
    population = create_population(POPULATION_SIZE, NUM_GENES)

    best_sequence: list[int] = []
    best_fitness = float("-inf")

    # Step 9: Iterate
    for generation in range(1, NUM_GENERATIONS + 1):
        fitnesses = evaluate_population(population)

        for seq, fit in zip(population, fitnesses):
            if fit > best_fitness:
                best_fitness = fit
                best_sequence = seq[:]

        next_population: list[list[int]] = [best_sequence[:]]  # Elitism
        while len(next_population) < POPULATION_SIZE:
            p1 = select_sequence(population, fitnesses)
            p2 = select_sequence(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            next_population.append(mutate(c1))
            if len(next_population) < POPULATION_SIZE:
                next_population.append(mutate(c2))

        population = next_population

        if generation % 15 == 0 or generation == 1:
            w, n = express_genes(best_sequence)
            print(
                f"Generation {generation:3d} | Best Yield: {best_fitness:.4f} t/ha "
                f"| Water: {w:.1f} mm, Nitrogen: {n:.1f} kg/ha"
            )

    # Step 10: Output the Best Solution
    opt_water, opt_nitrogen = express_genes(best_sequence)
    print("\n--- Gene Expression Algorithm Final Result ---")
    print(f"Best Genetic Sequence : {''.join(map(str, best_sequence))}")
    print(f"Optimal Irrigation    : {opt_water:.2f} mm")
    print(f"Optimal Nitrogen      : {opt_nitrogen:.2f} kg/ha")
    print(f"Maximum Crop Yield    : {best_fitness:.4f} tons/hectare")


if __name__ == "__main__":
    run_gene_expression_algorithm()
