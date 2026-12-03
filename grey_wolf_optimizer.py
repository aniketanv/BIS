"""
Grey Wolf Optimizer (GWO)
Application: Chemical Reactor Temperature and Pressure Optimization for Maximum Net Yield
"""

import math
import random


# Step 1: Define the Problem
def reactor_net_yield(temperature: float, pressure: float) -> float:
    """
    Maximize net profit yield (%) of a catalytic chemical reactor.
    - temperature: reactor temperature in Kelvin [300, 600]
    - pressure: operating pressure in atm [1, 20]
    Peak reaction yield occurs near T=465 K and P=11.5 atm, minus
    operating energy/safety cost at extreme temperature and pressure.
    """
    conversion = 92.0 * math.exp(
        -(((temperature - 465.0) / 55.0) ** 2 + ((pressure - 11.5) / 4.0) ** 2)
    )
    energy_cost = 0.015 * (temperature - 300.0) + 0.35 * pressure
    return conversion - energy_cost


# Step 2: Initialize Parameters
NUM_WOLVES = 30
NUM_ITERATIONS = 70
BOUNDS = [(300.0, 600.0), (1.0, 20.0)]  # (temperature K, pressure atm)


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def run_gwo() -> None:
    print("Student Name: Aniketan Vijapur | USN: 1BM25CS412")
    random.seed(42)

    # Step 3: Initialize Population
    wolves = [
        [random.uniform(*BOUNDS[0]), random.uniform(*BOUNDS[1])]
        for _ in range(NUM_WOLVES)
    ]

    alpha_pos, alpha_score = [0.0, 0.0], float("-inf")
    beta_pos, beta_score = [0.0, 0.0], float("-inf")
    delta_pos, delta_score = [0.0, 0.0], float("-inf")

    # Step 6: Iterate
    for iteration in range(1, NUM_ITERATIONS + 1):
        # Step 4: Evaluate Fitness and update Alpha, Beta, Delta leaders
        for wolf in wolves:
            score = reactor_net_yield(wolf[0], wolf[1])
            if score > alpha_score:
                delta_score, delta_pos = beta_score, beta_pos[:]
                beta_score, beta_pos = alpha_score, alpha_pos[:]
                alpha_score, alpha_pos = score, wolf[:]
            elif score > beta_score:
                delta_score, delta_pos = beta_score, beta_pos[:]
                beta_score, beta_pos = score, wolf[:]
            elif score > delta_score:
                delta_score, delta_pos = score, wolf[:]

        # Linearly decreasing parameter 'a' from 2 to 0
        a = 2.0 * (1.0 - (iteration - 1) / NUM_ITERATIONS)

        # Step 5: Update Positions of omega wolves based on alpha, beta, delta
        for i in range(NUM_WOLVES):
            new_pos = [0.0, 0.0]
            for d in range(2):
                r1, r2 = random.random(), random.random()
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = abs(C1 * alpha_pos[d] - wolves[i][d])
                X1 = alpha_pos[d] - A1 * D_alpha

                r1, r2 = random.random(), random.random()
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = abs(C2 * beta_pos[d] - wolves[i][d])
                X2 = beta_pos[d] - A2 * D_beta

                r1, r2 = random.random(), random.random()
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = abs(C3 * delta_pos[d] - wolves[i][d])
                X3 = delta_pos[d] - A3 * D_delta

                new_pos[d] = clamp((X1 + X2 + X3) / 3.0, BOUNDS[d][0], BOUNDS[d][1])
            wolves[i] = new_pos

        if iteration % 15 == 0 or iteration == 1:
            print(
                f"Iteration {iteration:3d} | Best Net Yield: {alpha_score:.4f}% "
                f"| T={alpha_pos[0]:.2f} K, P={alpha_pos[1]:.2f} atm"
            )

    # Step 7: Output the Best Solution
    print("\n--- Grey Wolf Optimizer Final Result ---")
    print(f"Optimal Temperature : {alpha_pos[0]:.2f} K")
    print(f"Optimal Pressure    : {alpha_pos[1]:.2f} atm")
    print(f"Maximum Net Yield   : {alpha_score:.4f}%")


if __name__ == "__main__":
    run_gwo()
