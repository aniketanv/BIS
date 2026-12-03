"""
Parallel Cellular Algorithm (PCA)
Application: 2D Heat Sink Fin Spacing and Airflow Velocity Optimization to Minimize CPU Temperature
"""

from concurrent.futures import ThreadPoolExecutor
import math
import random


# Step 1: Define the Problem
def cpu_junction_temperature(fin_spacing: float, airflow: float) -> float:
    """
    Minimize steady-state CPU junction temperature (deg C).
    - fin_spacing: spacing between heat sink fins in mm [1.0, 8.0]
    - airflow: fan airflow velocity in m/s [0.5, 6.0]
    Too narrow fin spacing restricts airflow; too wide reduces surface area.
    """
    thermal_resistance = 0.28 + 0.09 * ((fin_spacing - 3.2) ** 2)
    convection_cooling = 18.0 / (airflow + 0.6)
    fan_heat_penalty = 0.35 * (airflow - 3.8) ** 2
    ambient_temp = 28.0
    return ambient_temp + 65.0 * thermal_resistance * 0.45 + convection_cooling + fan_heat_penalty


# Step 2: Initialize Parameters
GRID_ROWS = 6
GRID_COLS = 6
NUM_CELLS = GRID_ROWS * GRID_COLS
NEIGHBORHOOD_STRUCTURE = "Von Neumann (4-neighbor toroidal)"
NUM_ITERATIONS = 50
BOUNDS = [(1.0, 8.0), (0.5, 6.0)]  # (fin_spacing mm, airflow m/s)


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def get_von_neumann_neighbors(r: int, c: int) -> list[tuple[int, int]]:
    """Return 4-connected neighbors on a toroidal 2D grid."""
    return [
        ((r - 1) % GRID_ROWS, c),
        ((r + 1) % GRID_ROWS, c),
        (r, (c - 1) % GRID_COLS),
        (r, (c + 1) % GRID_COLS),
    ]


def run_parallel_cellular_algorithm() -> None:
    print("Student Name: Aniketan Vijapur | USN: 1BM25CS412")
    random.seed(42)

    # Step 3: Initialize Population (2D cellular grid)
    grid = [
        [
            [random.uniform(*BOUNDS[0]), random.uniform(*BOUNDS[1])]
            for _ in range(GRID_COLS)
        ]
        for _ in range(GRID_ROWS)
    ]

    best_solution = [0.0, 0.0]
    best_temp = float("inf")

    def evaluate_cell(pos: list[float]) -> float:
        return cpu_junction_temperature(pos[0], pos[1])

    def update_cell(args: tuple[int, int, list[list[list[float]]], list[list[float]]]) -> list[float]:
        r, c, current_grid, current_fitness = args
        neighbors = get_von_neumann_neighbors(r, c)
        # Find the fittest neighbor (lowest temperature)
        best_nr, best_nc = min(neighbors, key=lambda rc: current_fitness[rc[0]][rc[1]])

        cell = current_grid[r][c]
        if current_fitness[best_nr][best_nc] < current_fitness[r][c]:
            target = current_grid[best_nr][best_nc]
            step = random.uniform(0.3, 0.7)
            updated = [
                clamp(cell[d] + step * (target[d] - cell[d]) + random.gauss(0, 0.08), *BOUNDS[d])
                for d in range(2)
            ]
        else:
            # Local exploration if this cell is already better than its neighbors
            updated = [
                clamp(cell[d] + random.gauss(0, 0.12), *BOUNDS[d]) for d in range(2)
            ]
        return updated

    with ThreadPoolExecutor(max_workers=4) as executor:
        # Step 6: Iterate
        for iteration in range(1, NUM_ITERATIONS + 1):
            # Step 4: Evaluate Fitness in parallel
            flat_cells = [grid[r][c] for r in range(GRID_ROWS) for c in range(GRID_COLS)]
            flat_fitness = list(executor.map(evaluate_cell, flat_cells))
            fitness_grid = [
                flat_fitness[r * GRID_COLS : (r + 1) * GRID_COLS]
                for r in range(GRID_ROWS)
            ]

            for r in range(GRID_ROWS):
                for c in range(GRID_COLS):
                    if fitness_grid[r][c] < best_temp:
                        best_temp = fitness_grid[r][c]
                        best_solution = grid[r][c][:]

            # Step 5: Update States in parallel based on neighborhood rules
            tasks = [
                (r, c, grid, fitness_grid)
                for r in range(GRID_ROWS)
                for c in range(GRID_COLS)
            ]
            updated_flat = list(executor.map(update_cell, tasks))
            grid = [
                updated_flat[r * GRID_COLS : (r + 1) * GRID_COLS]
                for r in range(GRID_ROWS)
            ]

            if iteration % 10 == 0 or iteration == 1:
                print(
                    f"Iteration {iteration:3d} | Min CPU Temp: {best_temp:.2f} C "
                    f"| Fin Spacing: {best_solution[0]:.2f} mm, Airflow: {best_solution[1]:.2f} m/s"
                )

    # Step 7: Output the Best Solution
    print("\n--- Parallel Cellular Algorithm Final Result ---")
    print(f"Grid Size            : {GRID_ROWS}x{GRID_COLS} ({NUM_CELLS} cells, {NEIGHBORHOOD_STRUCTURE})")
    print(f"Optimal Fin Spacing  : {best_solution[0]:.3f} mm")
    print(f"Optimal Airflow      : {best_solution[1]:.3f} m/s")
    print(f"Minimum CPU Temp     : {best_temp:.2f} deg C")


if __name__ == "__main__":
    run_parallel_cellular_algorithm()
