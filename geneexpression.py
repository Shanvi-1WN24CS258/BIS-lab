
import numpy as np
import random

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# STEP 1: Generate sample dataset

rng = np.random.default_rng(42)

n = 280

irr = rng.uniform(0, 1000, n)
temp = rng.uniform(15, 45, n)
hour = rng.uniform(6, 18, n)

# Normalize input variables
X = np.column_stack([
    irr / 1000,
    (temp - 30) / 15,
    (hour - 12) / 6
])

# Generate synthetic solar power output
# Normalized output for a 5 kW solar system

y = (
    0.65 * X[:, 0]
    + 0.25 * (1 - X[:, 1]) / 2
    + 0.10
)

y = np.clip(y, 0, 1)

# STEP 2: Split dataset

Xtr, Xte, ytr, yte = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

# STEP 3: Define GEP functions and terminals

FUNCS = ['+', '-', '*', '/']

VARS = ['irr', 'temp', 'hour']

CONST = {
    'c0': 0.0,
    'c01': 0.1,
    'c05': 0.5,
    'c1': 1.0,
    'c2': 2.0
}

TERMS = VARS + list(CONST)

# GEP chromosome structure

HEAD = 7
TAIL = HEAD + 1
L = HEAD + TAIL

# STEP 4: Generate chromosomes

def sym(i):
    if i < HEAD:
        return random.choice(FUNCS + TERMS)
    return random.choice(TERMS)

def make_gene():
    return (
        [random.choice(FUNCS)]
        + [sym(i) for i in range(1, L)]
    )

# STEP 5: Decode chromosome into expression tree

def decode(g):

    root = [g[0], []]

    queue = [root]
    j = 1

    while queue and j < L:

        node = queue.pop(0)

        if node[0] in FUNCS:

            for _ in range(2):

                if j >= L:
                    break

                child = [g[j], []]

                j += 1
                node[1].append(child)

                if child[0] in FUNCS:
                    queue.append(child)

    return root

# STEP 6: Evaluate expression tree

def eval_tree(node, X):

    s, children = node

    if s in VARS:
        return X[:, VARS.index(s)]

    if s in CONST:
        return np.full(len(X), CONST[s])

    if len(children) < 2:
        return np.zeros(len(X))

    a = eval_tree(children[0], X)
    b = eval_tree(children[1], X)

    with np.errstate(all='ignore'):

        if s == '+':
            z = a + b

        elif s == '-':
            z = a - b

        elif s == '*':
            z = a * b

        else:
            z = np.divide(
                a, b,
                out=np.ones_like(a),
                where=np.abs(b) > 1e-3
            )

    return np.nan_to_num(
        np.clip(z, -10, 10),
        nan=0,
        posinf=10,
        neginf=-10
    )

# STEP 7: Prediction

def predict(g, X):
    return eval_tree(decode(g), X)

# STEP 8: Fitness function

def fitness(g):

    p = predict(g, Xtr)

    return float(
        np.mean(np.minimum((p-ytr)**2, 1e8))
    )

# STEP 9: Tournament selection

def tournament(pop, scores):

    ids = random.sample(range(len(pop)), 3)

    return pop[min(
        ids, key=lambda i: scores[i]
    )][:]

# STEP 10: Mutation

def mutate(g, rate=0.04):

    z = g[:]

    for i in range(1, L):

        if random.random() < rate:
            z[i] = sym(i)

    return z

# STEP 11: Crossover

def crossover(a, b):

    if random.random() < 0.70:

        k = random.randrange(1, L)

        return (
            a[:k] + b[k:],
            b[:k] + a[k:]
        )

    return a[:], b[:]

# STEP 12: Convert expression tree to equation

def expression(node):

    s, children = node

    if s in TERMS:
        return s

    if len(children) < 2:
        return s

    return (
        f"({expression(children[0])} "
        f"{s} {expression(children[1])})"
    )

# STEP 13: Initialize population

random.seed(7)

POP_SIZE = 200
GENERATIONS = 300

population = [
    make_gene() for _ in range(POP_SIZE)
]

# STEP 14: GEP evolution

for generation in range(GENERATIONS):

    scores = [fitness(g) for g in population]

    order = np.argsort(scores)

    # Preserve five best chromosomes
    new_population = [
        population[i][:]
        for i in order[:5]
    ]

    while len(new_population) < POP_SIZE:

        p1 = tournament(population, scores)
        p2 = tournament(population, scores)

        child1, child2 = crossover(p1, p2)

        new_population.append(mutate(child1))

        if len(new_population) < POP_SIZE:
            new_population.append(mutate(child2))

    population = new_population

# STEP 15: Select best chromosome

scores = [fitness(g) for g in population]

best = population[int(np.argmin(scores))]

# STEP 16: Test model

predictions = predict(best, Xte)

print("Best evolved expression:",
      expression(decode(best)))

print("Training MSE:", round(fitness(best), 6))

print("Test MAE:",
      round(mean_absolute_error(yte, predictions), 4))

print("Test RMSE:",
      round(mean_squared_error(yte, predictions)**0.5, 4))

print("Test R2:",
      round(r2_score(yte, predictions), 4))

print("Actual PV output (first 8 kW):",
      np.round(yte[:8]*5, 3).tolist())

print("Predicted PV output (first 8 kW):",
      np.round(predictions[:8]*5, 3).tolist())
