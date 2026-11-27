
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Reproducible random numbers
rng = np.random.default_rng(42)

# Load Breast Cancer dataset
data = load_breast_cancer()
X = data.data
y = data.target

n_features = X.shape[1]

# KNN classifier with 5 neighbours
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

# 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Fitness function
def fitness(mask):

    if not np.any(mask):
        return 1.0

    scores = cross_val_score(
        model,
        X[:, mask],
        y,
        cv=cv,
        scoring="accuracy"
    )

    error = 1 - scores.mean()

    # Paper's weighted objective function
    return 0.99 * error + 0.01 * (
        mask.sum() / n_features
    )


# Convert continuous position into binary features
def binary_position(position):

    probability = 1 / (
        1 + np.exp(-np.clip(position, -20, 20))
    )

    return rng.random(position.size) < probability


# Simplified GWO-SRS implementation
def gwo_srs(population_size=7, iterations=20):

    # Initialize wolves
    wolves = rng.uniform(
        -1, 1,
        size=(population_size, n_features)
    )

    masks = np.array([
        binary_position(w) for w in wolves
    ])

    # Ensure every wolf selects at least one feature
    for mask in masks:
        if not mask.any():
            mask[rng.integers(n_features)] = True

    best_mask = None
    best_score = float("inf")

    for t in range(iterations):

        # Calculate fitness
        scores = np.array([
            fitness(mask) for mask in masks
        ])

        # Identify Alpha, Beta and Delta
        order = np.argsort(scores)

        alpha = masks[order[0]]
        beta = masks[order[1]]
        delta = masks[order[2]]

        if scores[order[0]] < best_score:
            best_score = scores[order[0]]
            best_mask = masks[order[0]].copy()

        # GWO position update
        a = 2 - 2 * t / max(1, iterations - 1)

        new_masks = []

        for wolf in masks:

            positions = []

            for leader in (alpha, beta, delta):

                r1 = rng.random(n_features)
                r2 = rng.random(n_features)

                A = 2 * a * r1 - a
                C = 2 * r2

                D = np.abs(
                    C * leader.astype(float)
                    - wolf.astype(float)
                )

                positions.append(
                    leader.astype(float) - A * D
                )

            new_position = np.mean(positions, axis=0)

            new_mask = binary_position(new_position)

            if not new_mask.any():
                new_mask[rng.integers(n_features)] = True

            new_masks.append(new_mask)

        masks = np.array(new_masks)

        # SELF-REPULSION STRATEGY
        # Try removing each selected feature from
        # the best wolf and retain improvements.

        candidate = best_mask.copy()
        candidate_score = fitness(candidate)

        for j in np.where(candidate)[0]:

            trial = candidate.copy()

            # Remove one selected feature
            trial[j] = False

            if trial.any():

                trial_score = fitness(trial)

                # Keep the change if fitness improves
                if trial_score < candidate_score:

                    candidate = trial
                    candidate_score = trial_score

        if candidate_score < best_score:

            best_mask = candidate.copy()
            best_score = candidate_score

    return best_mask, best_score


# Run the algorithm
selected_mask, final_fitness = gwo_srs()

# Evaluate final selected features
final_scores = cross_val_score(
    model,
    X[:, selected_mask],
    y,
    cv=cv,
    scoring="accuracy"
)

# Display results
print("Dataset: Breast Cancer Wisconsin")
print("Total features:", n_features)

print("Selected features:", selected_mask.sum())

print("Selected feature names:")
print(data.feature_names[selected_mask])

print("5-fold CV accuracy:", round(final_scores.mean(), 4))

print("5-fold CV error:", round(
    1 - final_scores.mean(), 4
))

print("Final fitness:", round(final_fitness, 4))
