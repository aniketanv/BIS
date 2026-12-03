"""
Ant Colony Optimization (ACO) for the Traveling Salesman Problem (TSP)
Application: Delivery Drone Route Optimization Across 10 Urban Drop-off Hubs
"""

import math
import random


# Step 1: Define the Problem (Hub names and 2D coordinates in km)
HUBS = [
    ("Depot", (0.0, 0.0)),
    ("Indiranagar", (4.5, 1.2)),
    ("Koramangala", (3.2, -3.5)),
    ("Whitefield", (12.0, 2.0)),
    ("Jayanagar", (-1.5, -4.2)),
    ("Malleshwaram", (-3.8, 3.6)),
    ("Hebbal", (-1.0, 8.5)),
    ("ElectronicCity", (5.5, -10.0)),
    ("Yelahanka", (0.5, 13.0)),
    ("HSR_Layout", (4.8, -5.8)),
]


def euclidean_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# Step 2: Initialize Parameters
NUM_ANTS = 20
ALPHA = 1.0            # Importance of pheromone
BETA = 3.0             # Importance of heuristic information (1 / distance)
RHO = 0.5              # Pheromone evaporation rate
INITIAL_PHEROMONE = 1.0
Q = 100.0              # Pheromone deposit constant
NUM_ITERATIONS = 60


def run_aco_tsp() -> None:
    print("Student Name: Aniketan Vijapur | USN: 1BM25CS412")
    random.seed(42)
    n = len(HUBS)

    distances = [
        [euclidean_distance(HUBS[i][1], HUBS[j][1]) for j in range(n)]
        for i in range(n)
    ]
    pheromones = [[INITIAL_PHEROMONE for _ in range(n)] for _ in range(n)]

    best_route: list[int] = []
    best_distance = float("inf")

    # Step 5: Iterate
    for iteration in range(1, NUM_ITERATIONS + 1):
        all_routes: list[tuple[list[int], float]] = []

        # Step 3: Construct Solutions
        for _ in range(NUM_ANTS):
            start_city = 0  # Always start at Depot
            visited = [False] * n
            visited[start_city] = True
            route = [start_city]
            total_dist = 0.0

            current = start_city
            for _ in range(n - 1):
                unvisited = [c for c in range(n) if not visited[c]]
                weights = []
                for nxt in unvisited:
                    tau = pheromones[current][nxt] ** ALPHA
                    eta = (1.0 / (distances[current][nxt] + 1e-9)) ** BETA
                    weights.append(tau * eta)

                total_weight = sum(weights)
                if total_weight == 0:
                    chosen = random.choice(unvisited)
                else:
                    probabilities = [w / total_weight for w in weights]
                    chosen = random.choices(unvisited, weights=probabilities, k=1)[0]

                route.append(chosen)
                visited[chosen] = True
                total_dist += distances[current][chosen]
                current = chosen

            # Return to Depot
            total_dist += distances[current][start_city]
            route.append(start_city)
            all_routes.append((route, total_dist))

            if total_dist < best_distance:
                best_distance = total_dist
                best_route = route

        # Step 4: Update Pheromones
        for i in range(n):
            for j in range(n):
                pheromones[i][j] *= (1.0 - RHO)

        for route, dist in all_routes:
            deposit = Q / dist
            for idx in range(len(route) - 1):
                u, v = route[idx], route[idx + 1]
                pheromones[u][v] += deposit
                pheromones[v][u] += deposit

        if iteration % 15 == 0 or iteration == 1:
            print(f"Iteration {iteration:3d} | Best Route Distance: {best_distance:.2f} km")

    # Step 6: Output the Best Solution
    named_route = " -> ".join(HUBS[idx][0] for idx in best_route)
    print("\n--- ACO TSP Final Result ---")
    print(f"Shortest Delivery Distance : {best_distance:.2f} km")
    print(f"Optimal Route              : {named_route}")


if __name__ == "__main__":
    run_aco_tsp()
