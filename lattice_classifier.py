import numpy as np
from lattice_preprocessor import LatticePreprocessor


# Wrapper class for lattice preprocessor that can be used as a model
class LatticeClassifier(object):

    DistanceMetrics = LatticePreprocessor.DistanceMetrics

    def __init__(self, k_forgetful: int = 2, k_neighbors: int = 2,
                 distance_metric: DistanceMetrics = DistanceMetrics.EUCLIDEAN):
        self.lattice_preprocessor = None
        self.k_forgetful = k_forgetful
        self.k_neighbors = k_neighbors
        self.distance_metric = distance_metric


    # Given a list of data points and labels, set up a lattice and encode the data
    def fit(self, X, y, k_forgetful: int = -1):
        self.lattice_preprocessor = LatticePreprocessor(distance_metric = self.distance_metric)
        self.lattice_preprocessor.to_lattice_lazy(X, y, self.k_forgetful if k_forgetful == -1 else k_forgetful)


    # Predict class labels for a given list of data points
    def predict(self, X: np.ndarray, k_neighbors: int = -1):
        labels = [0 for i in range(len(X))]
        for i in range(len(X)):
            labels[i] = self.lattice_preprocessor.classify(X[i],
                                                           self.k_neighbors if k_neighbors == -1 else k_neighbors)
        return labels