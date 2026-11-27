import numpy as np
import math

# Synthetic healthcare sensor network
# Each pair represents two nodes that cannot
# transmit in the same time slot.

n_nodes = 8
max_slots = 4

conflicts = [
    (0, 1), (0, 2), (1, 2),
    (1, 3), (2, 4), (3, 4),
    (3, 5), (4, 5), (4, 6),
    (5, 7), (6, 7)
]

# Calculate Levy flight steps
def levy_flight(rng, size, beta=1.5):

    sigma = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta
           * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)

    u = rng.normal(0, sigma, size)
    v = rng.normal(0, 1, size)

    return u / (np.abs(v) ** (1 / beta) + 1e-12)


# Fitness function
def fitness(position):

    slots = np.mod(np.rint(position).astype(int), max_slots)

    # Count conflicting transmissions
    collisions = sum(
        slots[a] == slots[b] for a, b in conflicts
    )

    # Count distinct time slots used
    used_slots = len(set(slots))

    # Prioritize collision-free schedules
    score = collisions * 100 + used_slots

    return score, slots


# Cuckoo Search Algorithm
def cuckoo_search():

    rng = np.random.default_rng(7)

    nests_count = 25
    iterations = 250
    pa = 0.25
    step_size = 0.35

    # Step 1: Initialize nests randomly
    nests = rng.uniform(
        0, max_slots, (nests_count, n_nodes)
    )

    scores = np.array([
        fitness(nest)[0] for nest in nests
    ], dtype=float)

    best_idx = np.argmin(scores)
    best = nests[best_idx].copy()
    best_score = scores[best_idx]

    # Step 2: Search for better schedules
    for _ in range(iterations):

        # Select a random nest
        i = rng.integers(nests_count)

        # Step 3: Generate new solution using Levy flight
        candidate = (
            nests[i]
            + step_size * levy_flight(rng, n_nodes)
            * (nests[i] - best)
        )

        candidate = np.mod(candidate, max_slots)

        candidate_score = fitness(candidate)[0]

        # Step 4: Replace a randomly selected nest
        j = rng.integers(nests_count)

        if candidate_score < scores[j]:
            nests[j] = candidate
            scores[j] = candidate_score

        # Step 5: Abandon poor nests
        abandon_count = max(1, int(pa * nests_count))

        worst = np.argsort(scores)[-abandon_count:]

        nests[worst] = rng.uniform(
            0, max_slots, (abandon_count, n_nodes)
        )

        scores[worst] = [
            fitness(nest)[0] for nest in nests[worst]
        ]

        # Step 6: Retain the best solution
        current = np.argmin(scores)

        if scores[current] < best_score:
            best = nests[current].copy()
            best_score = scores[current]

    return fitness(best)


# Execute algorithm
best_score, best_slots = cuckoo_search()

print("Best slot assignment:")

for node, slot in enumerate(best_slots, start=1):
    print(f"Sensor node {node}: Time slot {slot}")

collisions = sum(
    best_slots[a] == best_slots[b]
    for a, b in conflicts
)

print("\nNumber of conflicting transmissions:", collisions)
print("Number of time slots used:", len(set(best_slots)))
print("Fitness value:", best_score)
