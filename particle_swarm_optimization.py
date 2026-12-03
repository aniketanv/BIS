"""
Particle Swarm Optimization (PSO) for Function Optimization
Application: Minimizing Material Cost of a Cylindrical Industrial Storage Tank
"""

import math
import random


# Step 1: Define the Problem
REQUIRED_VOLUME = 500.0  # cubic meters


def tank_material_cost(radius: float, height: float) -> float:
    """
    Minimize total material cost ($) of a closed cylindrical storage tank.
    Wall/base/top cost is proportional to surface area ($120 per m^2),
    with a penalty if volume falls below REQUIRED_VOLUME.
    """
    surface_area = 2 * math.pi * radius * height + 2 * math.pi * (radius ** 2)
    cost = 120.0 * surface_area

    volume = math.pi * (radius ** 2) * height
    if volume < REQUIRED_VOLUME:
        cost += 5000.0 * (REQUIRED_VOLUME - volume) ** 2
    return cost


# Step 2: Initialize Parameters
NUM_PARTICLES = 35
INERTIA_WEIGHT = 0.72
COGNITIVE_COEFF = 1.49  # c1
SOCIAL_COEFF = 1.49     # c2
NUM_ITERATIONS = 80
BOUNDS = [(1.0, 12.0), (1.0, 20.0)]  # (radius, height) in meters


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def run_pso() -> None:
    print("Student Name: Aniketan Vijapur | USN: 1BM25CS412")
    random.seed(42)

    # Step 3: Initialize Particles (positions and velocities)
    positions = [
        [random.uniform(*BOUNDS[0]), random.uniform(*BOUNDS[1])]
        for _ in range(NUM_PARTICLES)
    ]
    velocities = [
        [random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0)]
        for _ in range(NUM_PARTICLES)
    ]

    # Step 4: Evaluate Initial Fitness
    pbest_positions = [pos[:] for pos in positions]
    pbest_scores = [tank_material_cost(pos[0], pos[1]) for pos in positions]

    gbest_index = min(range(NUM_PARTICLES), key=lambda i: pbest_scores[i])
    gbest_position = pbest_positions[gbest_index][:]
    gbest_score = pbest_scores[gbest_index]

    # Step 6: Iterate
    for iteration in range(1, NUM_ITERATIONS + 1):
        # Step 5: Update Velocities and Positions
        for i in range(NUM_PARTICLES):
            for d in range(2):
                r1, r2 = random.random(), random.random()
                cognitive = COGNITIVE_COEFF * r1 * (pbest_positions[i][d] - positions[i][d])
                social = SOCIAL_COEFF * r2 * (gbest_position[d] - positions[i][d])
                velocities[i][d] = INERTIA_WEIGHT * velocities[i][d] + cognitive + social
                positions[i][d] = clamp(
                    positions[i][d] + velocities[i][d], BOUNDS[d][0], BOUNDS[d][1]
                )

            score = tank_material_cost(positions[i][0], positions[i][1])
            if score < pbest_scores[i]:
                pbest_scores[i] = score
                pbest_positions[i] = positions[i][:]

                if score < gbest_score:
                    gbest_score = score
                    gbest_position = positions[i][:]

        if iteration % 20 == 0 or iteration == 1:
            vol = math.pi * (gbest_position[0] ** 2) * gbest_position[1]
            print(
                f"Iteration {iteration:3d} | Best Cost: ${gbest_score:,.2f} "
                f"| r={gbest_position[0]:.3f}m, h={gbest_position[1]:.3f}m, V={vol:.2f}m^3"
            )

    # Step 7: Output the Best Solution
    opt_r, opt_h = gbest_position
    opt_vol = math.pi * (opt_r ** 2) * opt_h
    print("\n--- PSO Final Result ---")
    print(f"Optimal Radius     : {opt_r:.4f} m")
    print(f"Optimal Height     : {opt_h:.4f} m")
    print(f"Tank Volume        : {opt_vol:.2f} m^3 (Target >= {REQUIRED_VOLUME} m^3)")
    print(f"Minimum Cost       : ${gbest_score:,.2f}")


if __name__ == "__main__":
    run_pso()
