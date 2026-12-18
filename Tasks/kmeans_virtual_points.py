
"""
K-Means Clustering on Virtual Points
Implementation from scratch without scikit-learn.
"""

import random
from pathlib import Path
import matplotlib.pyplot as plt


def generate_virtual_points(seed=42):
    random.seed(seed)
    centers = [(2, 2), (7, 7), (2, 8)]
    points = []

    for center_x, center_y in centers:
        for _ in range(30):
            x = random.gauss(center_x, 0.9)
            y = random.gauss(center_y, 0.9)
            points.append((x, y))

    return points


def distance_squared(point_a, point_b):
    return (
        (point_a[0] - point_b[0]) ** 2
        + (point_a[1] - point_b[1]) ** 2
    )


def calculate_mean(points):
    mean_x = sum(point[0] for point in points) / len(points)
    mean_y = sum(point[1] for point in points) / len(points)
    return mean_x, mean_y


def initialize_centroids(points, k, seed=42):
    rng = random.Random(seed)
    return rng.sample(points, k)


def assign_clusters(points, centroids):
    assignments = []

    for point in points:
        distances = [
            distance_squared(point, centroid)
            for centroid in centroids
        ]
        assignments.append(distances.index(min(distances)))

    return assignments


def update_centroids(points, assignments, centroids):
    new_centroids = []

    for cluster_index in range(len(centroids)):
        cluster_points = [
            points[i]
            for i in range(len(points))
            if assignments[i] == cluster_index
        ]

        if cluster_points:
            new_centroids.append(calculate_mean(cluster_points))
        else:
            new_centroids.append(centroids[cluster_index])

    return new_centroids


def kmeans(points, k, max_iterations=100, seed=42):
    if not points:
        raise ValueError("Points cannot be empty.")

    if k < 1 or k > len(points):
        raise ValueError("Invalid number of clusters.")

    centroids = initialize_centroids(points, k, seed)

    for iteration in range(1, max_iterations + 1):
        assignments = assign_clusters(points, centroids)

        new_centroids = update_centroids(
            points, assignments, centroids
        )

        movement = sum(
            distance_squared(old, new)
            for old, new in zip(centroids, new_centroids)
        )

        centroids = new_centroids

        if movement < 1e-12:
            assignments = assign_clusters(points, centroids)
            return centroids, assignments, iteration

    assignments = assign_clusters(points, centroids)
    return centroids, assignments, max_iterations


def plot_clusters(points, assignments, centroids, output_path):
    colors = [
        "#e76f51", "#2a9d8f", "#457b9d",
        "#e9c46a", "#9b5de5", "#f15bb5"
    ]

    plt.figure(figsize=(9, 6))

    for cluster_index in range(len(centroids)):
        cluster_points = [
            points[i]
            for i in range(len(points))
            if assignments[i] == cluster_index
        ]

        if cluster_points:
            x_values = [p[0] for p in cluster_points]
            y_values = [p[1] for p in cluster_points]

            plt.scatter(
                x_values,
                y_values,
                color=colors[cluster_index % len(colors)],
                label=f"Cluster {cluster_index + 1}",
                alpha=0.75
            )

    centroid_x = [c[0] for c in centroids]
    centroid_y = [c[1] for c in centroids]

    plt.scatter(
        centroid_x,
        centroid_y,
        marker="X",
        s=220,
        color="black",
        edgecolors="white",
        linewidths=1.2,
        label="Centroids"
    )

    plt.title("K-Means Clustering on Virtual Points")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    # Save the graph and display it on the screen
    plt.savefig(output_path, dpi=160)
    plt.show()
    plt.close()


def main():
    points = generate_virtual_points()
    k = 3

    centroids, assignments, iterations = kmeans(points, k)

    print("K-Means Clustering Results")
    print("--------------------------")
    print(f"Number of points: {len(points)}")
    print(f"Number of clusters (K): {k}")
    print(f"Iterations: {iterations}")

    for index, centroid in enumerate(centroids):
        cluster_size = assignments.count(index)

        print(
            f"Cluster {index + 1}: "
            f"Centroid = ({centroid[0]:.2f}, {centroid[1]:.2f}), "
            f"Points = {cluster_size}"
        )

    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    plot_path = output_dir / "kmeans_result.png"

    plot_clusters(
        points,
        assignments,
        centroids,
        plot_path
    )

    print(f"\nPlot saved to: {plot_path}")


if __name__ == "__main__":
    main()
