import numpy as np
from sklearn.metrics import pairwise_distances, pairwise_kernels
import sys

class KNN():

    def __init__(self, X_train, y_train, k: int = None, radius: float = None, dist: str = None, kernel: str = None, **kernel_params):
        self.X_train = X_train
        self.y_train = y_train
        self.k = k
        self.diststr = dist
        self.kernel = kernel
        self.kernel_params = kernel_params
        self.radius = radius

    def closest(self, X_test):
        if self.kernel:
            if self.kernel == "polynomial":
                similarities = pairwise_kernels(X_test, self.X_train, metric=self.kernel, **self.kernel_params)
                distances = -similarities
            else:
                similarities = pairwise_kernels(X_test, self.X_train, metric=self.kernel)
                distances = -similarities
        else:
            distances = pairwise_distances(X_test, self.X_train, self.diststr)
        sorted_indices = np.argsort(distances)
        neighbours = []
        if self.radius:
            # Get distances in sorted order for each point
            sorted_distances = np.take_along_axis(distances, sorted_indices, axis=1)
            
            # Find neighbors within radius for each point
            for i in range(len(X_test)):
                within_radius = sorted_distances[i] <= self.radius
                neighbor_idx = sorted_indices[i][within_radius]
                neighbours.append(neighbor_idx)
        else:
            neighbours = [sorted_indices[i, :self.k] for i in range(len(sorted_indices))]
        return neighbours, sorted_indices, distances

    def predict(self, X_test, exclude_self=False):
        neighbours, sorted_indices, distances = self.closest(X_test)
        predictions = []
        for i in range(len(neighbours)):
            neighbour_indices = neighbours[i]
            # If training data, exclude self (i.e. distance = 0)
            if exclude_self and len(neighbour_indices) > 0:
                if distances[i, neighbour_indices[0]] == 0:
                    neighbour_indices = neighbour_indices[1:]
            # If no neighbours, find next closest neighbour
            if len(neighbour_indices) == 0:
                neighbour_indices = sorted_indices[i, :1]
            # Find majority class in neighbour labels
            labels = self.y_train[neighbour_indices]
            u,c = np.unique(labels, return_counts=True)
            predictions.append(u[np.argmax(c)])
        return np.array(predictions)
