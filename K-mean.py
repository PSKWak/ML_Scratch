'''
1. Decide Clusters
2. Select random centroid
3. Assign Clusters
4. Move Centroids
5. Check Finish

'''
import random
class Kmeans:
    def __init__(self, n_clusters = 2, max_iterations = 100):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.centroids= None
gi

    def fit_predict(selfself,X):
        random.sample(range(0,X.shape[0], self.n_clusters))