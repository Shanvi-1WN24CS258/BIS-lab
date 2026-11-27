
import numpy as np

# SYNTHETIC SAMPLE DATA
# Values are in million cubic metres (MCM)

inflows = np.array([80.0, 60.0, 50.0])
demands = np.array([70.0, 65.0, 55.0])

initial_storage = 300.0
target_storage = 240.0
min_storage = 100.0
max_storage = 400.0
gate_capacity = 100.0

# Calculate fitness of a candidate solution
def evaluate(releases):

    storage = initial_storage
    penalty = 0.0

    for t in range(3):

        total_release = releases[t].sum()
        available = storage + inflows[t]

        # Penalize releasing more water than available
        if total_release > available:
            penalty += (total_release - available) * 1000

        storage = available - total_release

        # Check storage limits
        if storage < min_storage:
            penalty += (min_storage - storage) * 1000

        if storage > max_storage:
            penalty += (storage - max_storage) * 1000

        # Penalize unmet or excess demand
        penalty += abs(total_release - demands[t]) * 2

    # Maintain target final storage
    penalty += abs(storage - target_storage) * 3

    return penalty


# Initialize cellular population
rng = np.random.default_rng(7)

population_size = 30
generations = 80

n_months = 3
n_gates = 3

population = rng.uniform(
    0, 70,
    size=(population_size, n_months, n_gates)
)

best = None
best_score = float("inf")


# Parallel-style cellular updates
for generation in range(generations):

    scores = np.array([
        evaluate(candidate) for candidate in population
    ])

    # Sort candidates by fitness
    order = np.argsort(scores)

    population = population[order]
    scores = scores[order]

    # Store the best solution
    if scores[0] < best_score:
        best_score = scores[0]
        best = population[0].copy()

    new_population = population.copy()

    # Each cell uses information from its neighbors
    for i in range(population_size):

        left = population[(i - 1) % population_size]
        right = population[(i + 1) % population_size]

        if evaluate(left) < evaluate(right):
            neighbor_best = left
        else:
            neighbor_best = right

        # Move towards a better neighboring solution
        candidate = (
            0.7 * population[i]
            + 0.3 * neighbor_best
        )

        # Local search through small random changes
        candidate += rng.normal(
            0, 4, size=candidate.shape
        )

        candidate = np.clip(
            candidate, 0, gate_capacity
        )

        new_population[i] = candidate

    # Update all cells together
    population = new_population


# Display the best solution
best = np.round(best, 1)

print("Best demonstration objective score:",
      round(evaluate(best), 2))

print("Monthly releases by gate (upper, middle, lower), MCM:")

for month, row in enumerate(best, start=1):

    print(
        f"Month {month}: {row.tolist()} "
        f"| total = {row.sum():.1f}"
    )

final_storage = (
    initial_storage + inflows.sum() - best.sum()
)

print("Final storage (MCM):", round(final_storage, 1))
