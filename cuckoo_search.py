"""
Cuckoo Search (CS)
Application: Drone Cruise Speed and Altitude Optimization to Minimize Energy per Kilometer
"""

import math
import random


# Step 1: Define the Problem
def drone_energy_per_km(speed: float, altitude: float) -> float:
    """
    Estimate battery energy consumed (Wh/km) by a delivery drone.
    - speed: cruise speed in m/s [5, 25]
    - altitude: flight altitude in meters [20, 150]
    Aerodynamic drag increases with speed^2, while hover/induced power decreases
    with speed; higher altitude slightly reduces air density (drag) but costs
    climb/thin-air rotor effort.
    """
    induced_power = 240.0 / speed
    parasitic_drag = 0.045 * (speed ** 2) * math.exp(-altitude / 8500.0)
    altitude_penalty = 0.004 * ((altitude - 65.0) ** 2)
    return induced_power + parasitic_drag + altitude_penalty + 8.0


# Step 2: Initialize Parameters
NUM_NESTS = 25
PA = 0.25             # Probability of discovery (fraction of worst nests abandoned)
NUM_ITERATIONS = 80
LEVY_BETA = 1.5
BOUNDS = [(5.0, 25.0), (20.0, 150.0)]  # (speed m/s, altitude m)


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def levy_flight_step(beta: float = LEVY_BETA) -> float:
    """Generate a Lévy-distributed step using Mantegna's algorithm."""
    num = math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
    den = math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
    sigma_u = (num / den) ** (1.0 / beta)
    u = random.gauss(0.0, sigma_u)
    v = random.gauss(0.0, 1.0)
    return u / (abs(v) ** (1.0 / beta) + 1e-12)


def run_cuckoo_search() -> None:
    print("Student Name: Aniketan Vijapur | USN: 1BM25CS412")
    random.seed(42)

    # Step 3: Initialize Population (Nests)
    nests = [
        [random.uniform(*BOUNDS[0]), random.uniform(*BOUNDS[1])]
        for _ in range(NUM_NESTS)
    ]

    # Step 4: Evaluate Initial Fitness
    fitness = [drone_energy_per_km(n[0], n[1]) for n in nests]
    best_idx = min(range(NUM_NESTS), key=lambda i: fitness[i])
    best_nest = nests[best_idx][:]
    best_fitness = fitness[best_idx]

    # Step 7: Iterate
    for iteration in range(1, NUM_ITERATIONS + 1):
        # Step 5: Generate New Solutions via Lévy Flights
        for i in range(NUM_NESTS):
            step_scale = 0.05
            candidate = [
                clamp(
                    nests[i][d]
                    + step_scale * levy_flight_step() * (nests[i][d] - best_nest[d]),
                    BOUNDS[d][0],
                    BOUNDS[d][1],
                )
                for d in range(2)
            ]
            cand_fit = drone_energy_per_km(candidate[0], candidate[1])

            # Compare against a randomly chosen nest j
            j = random.randrange(NUM_NESTS)
            if cand_fit < fitness[j]:
                nests[j] = candidate
                fitness[j] = cand_fit

        # Step 6: Abandon Worst Nests
        num_abandon = max(1, int(PA * NUM_NESTS))
        worst_indices = sorted(range(NUM_NESTS), key=lambda i: fitness[i], reverse=True)[
            :num_abandon
        ]
        for idx in worst_indices:
            nests[idx] = [random.uniform(*BOUNDS[0]), random.uniform(*BOUNDS[1])]
            fitness[idx] = drone_energy_per_km(nests[idx][0], nests[idx][1])

        current_best_idx = min(range(NUM_NESTS), key=lambda i: fitness[i])
        if fitness[current_best_idx] < best_fitness:
            best_fitness = fitness[current_best_idx]
            best_nest = nests[current_best_idx][:]

        if iteration % 20 == 0 or iteration == 1:
            print(
                f"Iteration {iteration:3d} | Min Energy: {best_fitness:.4f} Wh/km "
                f"| Speed: {best_nest[0]:.2f} m/s, Altitude: {best_nest[1]:.2f} m"
            )

    # Step 8: Output the Best Solution
    print("\n--- Cuckoo Search Final Result ---")
    print(f"Optimal Cruise Speed : {best_nest[0]:.2f} m/s")
    print(f"Optimal Altitude     : {best_nest[1]:.2f} m")
    print(f"Minimum Energy Usage : {best_fitness:.4f} Wh/km")


if __name__ == "__main__":
    run_cuckoo_search()
