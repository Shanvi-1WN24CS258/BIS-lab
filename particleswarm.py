
import random
import statistics

random.seed(7)

# Sample cloud tasks (processing requirements)
tasks = [10, 8, 7, 6, 5, 4, 3, 2]

# Processing speeds of virtual machines
vms = [1.0, 1.5, 2.0]

num_tasks = len(tasks)
num_vms = len(vms)

# Calculate fitness of a particle
def evaluate(position):
    loads = [0.0] * num_vms

    for task, vm in enumerate(position):
        loads[vm] += tasks[task] / vms[vm]

    makespan = max(loads)
    imbalance = statistics.pstdev(loads)

    # Demonstration fitness function
    fitness = makespan + 0.2 * imbalance

    return fitness, loads, makespan, imbalance


# Initialize particles randomly
num_particles = 30
iterations = 100

particles = [
    [random.randrange(num_vms) for _ in range(num_tasks)]
    for _ in range(num_particles)
]

# Store personal best solutions
pbest = [p[:] for p in particles]
pbest_scores = [evaluate(p)[0] for p in particles]

# Find global best solution
best_index = min(range(num_particles),
                 key=lambda i: pbest_scores[i])

gbest = pbest[best_index][:]
gbest_score = pbest_scores[best_index]


# Discrete PSO optimization
for _ in range(iterations):

    for i, particle in enumerate(particles):

        new_particle = []

        for task in range(num_tasks):

            r = random.random()

            if r < 0.35:
                # Follow personal best
                new_particle.append(pbest[i][task])

            elif r < 0.75:
                # Follow global best
                new_particle.append(gbest[task])

            else:
                # Explore a random VM
                new_particle.append(random.randrange(num_vms))

        particles[i] = new_particle

        score = evaluate(new_particle)[0]

        # Update personal best
        if score < pbest_scores[i]:
            pbest[i] = new_particle[:]
            pbest_scores[i] = score

    # Update global best
    best_index = min(range(num_particles),
                     key=lambda i: pbest_scores[i])

    if pbest_scores[best_index] < gbest_score:
        gbest = pbest[best_index][:]
        gbest_score = pbest_scores[best_index]


# Display final scheduling solution
fitness, loads, makespan, imbalance = evaluate(gbest)

total_work = sum(tasks)
total_capacity = sum(vms) * makespan

utilization = total_work / total_capacity * 100

print("Best task-to-VM assignment:",
      [vm + 1 for vm in gbest])

print("VM completion times:",
      [round(x, 2) for x in loads])

print("Makespan:", round(makespan, 2))
print("Load imbalance:", round(imbalance, 2))
print("Average resource utilization:",
      round(utilization, 2), "%")

print("Fitness:", round(fitness, 2))
