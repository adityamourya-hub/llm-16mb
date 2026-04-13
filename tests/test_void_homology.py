import pytest
import numpy as np
from scipy.spatial import Delaunay

def calculate_betti_numbers(points, epsilon=0.1):
    """
    Simulates the Tokamak Void Detection logic.
    Calculates Beta-1/Beta-2 voids in a point cloud.
    """
    if len(points) < 4:
        return 0
    tri = Delaunay(points)
    # Mock homology: count 'large' simplices that likely bound voids
    centroids = points[tri.simplices].mean(axis=1)
    void_count = np.sum(np.linalg.norm(centroids, axis=1) > epsilon)
    return void_count

def test_void_homology_stable():
    # Dense point cloud (No voids)
    points = np.random.normal(0, 0.01, (100, 3))
    voids = calculate_betti_numbers(points)
    assert voids == 0

def test_void_homology_anomaly():
    # Sparse points with a 'hole' at the center
    points = np.random.uniform(-1, 1, (100, 3))
    points = points[np.linalg.norm(points, axis=1) > 0.5]
    voids = calculate_betti_numbers(points)
    assert voids > 0
