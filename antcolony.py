
import random
import collections

# -------------------------------
# 1. Environment initialization
# -------------------------------

WIDTH = 6
HEIGHT = 6

# Fixed obstacles
obstacles = {
    (1, 1), (1, 2), (3, 2),
    (4, 2), (2, 4)
}

# Starting positions of 3 robots
starts = [
    (0, 0),
    (5, 0),
    (0, 5)
]

# 12 task locations (synthetic data)
tasks = [
    (2, 0), (4, 0), (2, 1),
    (5, 2), (0, 3), (2, 3),
    (4, 3), (5, 4), (1, 5),
    (3, 5), (4, 5), (3, 0)
]


# -------------------------------
# 2. Find valid neighboring cells
# -------------------------------

def neighbors(position):

    x, y = position

    for nx, ny in [
        (x+1, y), (x-1, y),
        (x, y+1), (x, y-1)
    ]:

        if (0 <= nx < WIDTH and
            0 <= ny < HEIGHT and
            (nx, ny) not in obstacles):

            yield (nx, ny)


# -------------------------------
# 3. Find shortest path using BFS
# -------------------------------

def shortest_path(start, end):

    queue = collections.deque([start])
    previous = {start: None}

    while queue:

        current = queue.popleft()

        if current == end:
            break

        for nxt in neighbors(current):

            if nxt not in previous:

                previous[nxt] = current
                queue.append(nxt)

    if end not in previous:
        return None

    path = []
    current = end

    while current is not None:

        path.append(current)
        current = previous[current]

    return path[::-1]


# Precompute paths between all locations

nodes = starts + tasks
paths = {}

for a in nodes:
    for b in nodes:

        path = shortest_path(a, b)

        if path is not None:
            paths[(a, b)] = path


# -------------------------------
# 4. Calculate robot routes
# -------------------------------

def expand_route(robot, order):

    current = starts[robot]
    full_path = [current]

    for task_id in order:

        segment = paths[
            (current, tasks[task_id])
        ]

        full_path.extend(segment[1:])
        current = tasks[task_id]

    return full_path


# -------------------------------
# 5. Detect collision conflicts
# -------------------------------

def collision_count(route_paths):

    conflicts = 0

    max_length = max(
        len(path) for path in route_paths
    )

    # Keep robots at their final position
    # after they complete their routes.

    padded = [
        path + [path[-1]] *
        (max_length - len(path))
        for path in route_paths
    ]

    for t in range(1, max_length):

        for i in range(len(padded)):

            for j in range(i + 1, len(padded)):

                if padded[i][t] == padded[j][t]:
                    conflicts += 1

                elif (
                    padded[i][t-1] == padded[j][t]
                    and
                    padded[j][t-1] == padded[i][t]
                ):
                    conflicts += 1

    return conflicts


# -------------------------------
# 6. Fitness function
# -------------------------------

def route_cost(orders):

    route_paths = [
        expand_route(i, orders[i])
        for i in range(3)
    ]

    lengths = [
        len(path) - 1
        for path in route_paths
    ]

    collisions = collision_count(route_paths)

    makespan = max(lengths)

    distance = sum(lengths)

    fitness = (
        distance
        + 8 * collisions
        + 0.25 * makespan
    )

    return fitness, lengths, collisions


# -------------------------------
# 7. ACO initialization
# -------------------------------

random.seed(7)

ANTS = 28
ITERATIONS = 70

ALPHA = 1.0
BETA = 2.0

EVAPORATION = 0.25
Q = 80

# Pheromone associated with each
# robot, current location and next task.

pheromone = collections.defaultdict(
    lambda: 1.0
)

best_solution = None


# -------------------------------
# 8. Construct a solution using ants
# -------------------------------

def construct_solution():

    remaining = set(range(len(tasks)))

    orders = [[] for _ in starts]

    current = starts.copy()

    route_lengths = [0, 0, 0]

    while remaining:

        # Select a robot with a shorter
        # accumulated route.

        minimum = min(route_lengths)

        candidates = [
            i for i, value in enumerate(route_lengths)
            if value <= minimum + 1
        ]

        robot = random.choice(candidates)

        choices = []

        for task_id in remaining:

            distance = (
                len(paths[
                    (current[robot], tasks[task_id])
                ]) - 1
            )

            p = pheromone[
                (robot, current[robot], task_id)
            ] ** ALPHA

            h = (1 / (distance + 1)) ** BETA

            choices.append(
                (task_id, p * h, distance)
            )

        # Probabilistic task selection

        total = sum(item[1] for item in choices)

        pick = random.random() * total

        accumulated = 0

        for task_id, weight, distance in choices:

            accumulated += weight

            if accumulated >= pick:
                chosen = task_id
                break

        # Assign selected task to robot

        orders[robot].append(chosen)

        route_lengths[robot] += distance

        current[robot] = tasks[chosen]

        remaining.remove(chosen)

    return orders


# -------------------------------
# 9. Main ACO optimization loop
# -------------------------------

for iteration in range(ITERATIONS):

    iteration_best = None

    for ant in range(ANTS):

        solution = construct_solution()

        fitness, lengths, collisions = route_cost(
            solution
        )

        if (
            iteration_best is None
            or fitness < iteration_best[0]
        ):

            iteration_best = (
                fitness, solution, lengths, collisions
            )

        if (
            best_solution is None
            or fitness < best_solution[0]
        ):

            best_solution = (
                fitness,
                [r[:] for r in solution],
                lengths[:],
                collisions
            )

    # Pheromone evaporation

    for key in list(pheromone):

        pheromone[key] *= (1 - EVAPORATION)

    # Reinforce the iteration's best solution

    fitness, solution, _, _ = iteration_best

    for robot, order in enumerate(solution):

        current = starts[robot]

        for task_id in order:

            pheromone[
                (robot, current, task_id)
            ] += Q / fitness

            current = tasks[task_id]


# -------------------------------
# 10. Display final result
# -------------------------------

fitness, orders, lengths, collisions = best_solution

print("Best Fitness:", fitness)

for robot, order in enumerate(orders):

    task_names = [
        f"T{i+1}" for i in order
    ]

    print(
        f"Robot {robot+1}:",
        " -> ".join(task_names)
    )

    print(
        "Distance:",
        lengths[robot]
    )

print("Collision Conflicts:", collisions)
