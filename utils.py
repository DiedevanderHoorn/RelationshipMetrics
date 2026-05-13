import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from sklearn.manifold._t_sne import _joint_probabilities, _joint_probabilities_nn
from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import squareform
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix, issparse
import umap
import argparse
import json

def filter(similarity_matrix, t):
    treshold = t
    sorted = -np.sort(-similarity_matrix.ravel().copy())
    cum_sum = 0
    for val in sorted:
        cum_sum += val
        if cum_sum >= treshold:
            min = val  # determine the value of the last edge to be included in the graph
            return min

# The following two functions are adapted versions of the scikit-learn implementation of t-SNE.
# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause
def generate_t_sne_matrix_exact(X, perplexity):
    distance_matrix = pairwise_distances(X, metric='euclidean', squared=True)
    P = _joint_probabilities(distance_matrix, perplexity, 0)
    similarity_matrix = squareform(P)
    min_val = filter(similarity_matrix, 0.9)

    filtered = np.where(similarity_matrix >= min_val, similarity_matrix, 0)
    filtered_normalized = filtered / np.sum(filtered)

    return filtered_normalized

def generate_t_sne_matrix_bh(X, perplexity):
    n_neighbors = min(len(X) - 1, int(3.0 * perplexity + 1))
    # Find the nearest neighbors for every point
    knn = NearestNeighbors(
        algorithm="auto",
        n_neighbors=n_neighbors,
        metric="euclidean"
    )
           
    knn.fit(X)
           
    distances_nn = knn.kneighbors_graph(mode="distance")
            
    # Free the memory used by the ball_tree
    del knn

    # knn return the euclidean distance but we need it squared
    # to be consistent with the 'exact' method. Note that the
    # the method was derived using the euclidean method as in the
    # input space. Not sure of the implication of using a different
    # metric.
    distances_nn.data **= 2

    # compute the joint probability distribution for the input space
    P = _joint_probabilities_nn(distances_nn, perplexity, 0)

    similarity_matrix = P.toarray()

    min_val = filter(similarity_matrix, 0.9)

    filtered = np.where(similarity_matrix >= min_val, similarity_matrix, 0)
    filtered_normalized = filtered / np.sum(filtered)

    return filtered_normalized

def generate_similarity_matrix(X, perplexity, technique = 't-SNE', method='barnes_hut'):
    
    if technique == 't-SNE' and method == 'exact':
        similarity_matrix = generate_t_sne_matrix_exact(X, perplexity)
        similarity_matrix = similarity_matrix * 100 #prevents values in the matrix to get too small
        similarity_matrix = csr_matrix(similarity_matrix)

    elif technique == 't-SNE' and method == 'barnes_hut':
        similarity_matrix = generate_t_sne_matrix_bh(X, perplexity)
        similarity_matrix = similarity_matrix * 100 #prevents values in the matrix to get too small
        similarity_matrix = csr_matrix(similarity_matrix)

    elif technique == 'UMAP':
        mapper = umap.UMAP( n_neighbors=perplexity,
                        n_components=2,
                        metric='euclidean',
                        transform_mode='graph',
                        random_state = 42
                        )
        embedding = mapper.fit(X)
        similarity_matrix = embedding.graph_

    return similarity_matrix

def create_graph(similarity_matrix, y):
    if issparse(similarity_matrix):
        G = nx.from_scipy_sparse_array(similarity_matrix)
    else:
        G = nx.from_numpy_array(np.triu(similarity_matrix))
    G.edges(data=True)
    labels = dict(enumerate(y))
    nx.set_node_attributes(G, labels, 'label')
    return G

#any dataset should be in the data folder in numpy format
def load_data(folder, dataset):
    X = np.load(f"{folder}/{dataset}/X.npy", allow_pickle=True).astype(np.float64)
    y = np.load(f"{folder}/{dataset}/y.npy", allow_pickle=True).astype(np.int64)
    return X, y

def technique_checker(input):
    if input not in ["UMAP", "t-SNE"]:
        raise argparse.ArgumentTypeError('Technique should be UMAP or t-SNE')
    else:
        return input
    
def n_checker(input, size):
    if input < 2 or input >= size:
        raise ValueError(f'Neighborhood size must be between 2 and {size-1}')
    
def alpha_checker(input):
    if input < 0 or input > 1:
        raise ValueError("Alpha should be between 0 and 1.")
       
def check_inputs(n_neighbors, alpha, beta, size):
    n_checker(n_neighbors, size)
    alpha_checker(alpha)

def store_projection(embedding, filename):
    embedding_list =  [{"x": float(y_), "y": float(x_)} for x_, y_ in embedding]

    with open(filename, 'w') as f:
        json.dump(embedding_list, f, indent=2)

def load_embedding(path):
    with open(path, 'r') as f:
        data = json.load(f)
    embedding = np.array([[point["x"], point["y"]] for point in data])
    return embedding

def parse_input():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("-d", "--dataset", type=str, default="iris", help="Dataset to be used, either breastcancer, digits, iris, wine or a custom added dataset.")
    parser.add_argument("-n", "--neighborhood_size", type=int, default=15, help = "Neighborhood size, perplexity for t-SNE, n_neighbors for UMAP.")
    parser.add_argument("-t", "--technique", type=technique_checker, default="t-SNE", help="DR technique, UMAP or t-SNE.")
    parser.add_argument("-s", "--show", default=True, action="store_true", help="Boolean, if projections should show.")
    parser.add_argument("-a", "--alpha", type=float, default=0.25, help="Alpha value to be used for recall, the higher the alpha value, the denser the expected clusters should be.")
    parser.add_argument("-b", "--beta", type=float, default=0.25, help="Beta value for f-score, lower beta values emphasize precision more.")
    group = parser.add_argument_group("Estimation Options")
    group.add_argument("-e", "--estimate", action="store_true", help="Estimate neighborhood size automatically.")
    group.add_argument("-c", "--class_", type=int, help="Class index to optimize for (used when estimating).")

    args, _ = parser.parse_known_args()

    if not args.estimate:
        if args.neighborhood_size is None:
            raise ValueError("You must provide --neighborhood_size unless --estimate is set.")
    else:
        print("Estimating neighborhood size automatically — ignoring user input.")
    return args.neighborhood_size, args.technique, args.show, args.alpha, args.beta, args.dataset, args.estimate, args.class_