
import random

random.seed(7)

# Available next-hop choices for each sensor
parents = {
    0: [2, 3],
    1: [2, 4],
    2: [5, 6],
    3: [5, 7],
    4: [5, 6],
    5: [6, 7]
}

sensors = list(parents)

# Initial energy of each sensor
initial_energy = {i: 10.0 for i in sensors}

TX_COST = 1.0
RX_COST = 0.2

# Calculate fitness of a routing arrangement
def evaluate(chromosome):

    children = {i: 0 for i in sensors}

    for node, parent in zip(sensors, chromosome):
        if parent in children:
            children[parent] += 1

    level = {
        0: 3, 1: 3, 2: 2,
        3: 2, 4: 2, 5: 1,
        6: 0, 7: 0
    }

    order = sorted(sensors, key=lambda n: level[n])

    # Each sensor generates one packet
    packets_out = {i: 1 for i in sensors}

    # Calculate forwarded packets
    for node in order:
        parent = chromosome[sensors.index(node)]

        if parent in children:
            packets_out[parent] += packets_out[node]

    # Calculate energy consumption
    energy_used = {}

    for node in sensors:
        energy_used[node] = (
            TX_COST * packets_out[node]
            + RX_COST * children[node]
        )

    # Fitness: maximize minimum network lifetime
    lifetime = min(
        initial_energy[n] / energy_used[n]
        for n in sensors
    )

    return lifetime


# Generate a random routing arrangement
def make_individual():
    return [
        random.choice(parents[n])
        for n in sensors
    ]


# Select the best individual using tournament selection
def tournament(population, scores, k=3):

    contestants = random.sample(
        range(len(population)), k
    )

    winner = max(
        contestants,
        key=lambda idx: scores[idx]
    )

    return population[winner][:]


# Genetic Algorithm parameters
POP_SIZE = 40
GENERATIONS = 80
MUTATION_RATE = 0.15

# Create initial population
population = [
    make_individual()
    for _ in range(POP_SIZE)
]

# Genetic Algorithm
for generation in range(GENERATIONS):

    scores = [
        evaluate(ind)
        for ind in population
    ]

    # Preserve the best solution
    best_index = max(
        range(POP_SIZE),
        key=lambda i: scores[i]
    )

    new_population = [
        population[best_index][:]
    ]

    while len(new_population) < POP_SIZE:

        # Selection
        p1 = tournament(population, scores)
        p2 = tournament(population, scores)

        # Crossover
        cut = random.randint(1, len(sensors)-1)
        child = p1[:cut] + p2[cut:]

        # Mutation
        for gene, node in enumerate(sensors):

            if random.random() < MUTATION_RATE:
                child[gene] = random.choice(
                    parents[node]
                )

        new_population.append(child)

    population = new_population


# Display the best routing arrangement
best = max(population, key=evaluate)

print("Best next-hop choices (sensor -> next hop):")

for node, parent in zip(sensors, best):
    print(f"{node} -> {parent}")

print(
    "Estimated network lifetime (rounds):",
    f"{evaluate(best):.2f}"
)
