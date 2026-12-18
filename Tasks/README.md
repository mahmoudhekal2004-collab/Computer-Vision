# K-Means Clustering on Virtual Points

## Project idea
This project applies the K-Means clustering algorithm to artificial (virtual) 2D points.
It groups points according to their distance from cluster centers (centroids).

## Features
- Generates 90 virtual points in three naturally separated groups.
- Implements K-Means from scratch using Python.
- Assigns each point to its nearest centroid.
- Recalculates centroids using the mean of each cluster.
- Repeats until the centroids stop changing or the iteration limit is reached.
- Saves a scatter plot of the final clusters.

## Requirements
- Python 3.8+
- matplotlib

## How to run
1. Open a terminal inside the project folder.
2. Install the required library:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the program:

   ```bash
   python kmeans_virtual_points.py
   ```

4. Open `outputs/kmeans_result.png` to see the result.

## Main algorithm steps
1. Generate virtual points with X and Y coordinates.
2. Select K initial centroids.
3. Calculate the distance from every point to each centroid.
4. Assign every point to its nearest centroid.
5. Update each centroid to the mean of its assigned points.
6. Repeat the assignment and update steps until convergence.

## Project structure
```text
KMeans_Virtual_Points/
├── kmeans_virtual_points.py
├── requirements.txt
├── README.md
└── outputs/
    └── kmeans_result.png   # generated after running the program
```

## Notes
The implementation does not use scikit-learn for the clustering algorithm; the
main K-Means steps are written manually for learning purposes.
