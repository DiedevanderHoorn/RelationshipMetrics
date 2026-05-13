from t_sne_adapted import TSNE_p
from utils import load_data
from sklearn.manifold._t_sne import _joint_probabilities_nn
import numpy as np
import timeit
from sklearn.neighbors import NearestNeighbors
import umap
from umap.umap_ import simplicial_set_embedding
from sklearn.utils import check_random_state
import pandas as pd
from relationshipmetrics import RelationshipMetric
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

def umap_similarity_matrix(perplexity, X):
    mapper = umap.UMAP( n_neighbors=perplexity,
                        n_components=2,
                        metric='euclidean',
                        )
    mapper.fit(X)
    return mapper.graph_, mapper

def umap_mapping(X, embedding):
    simplicial_set_embedding(data = X, 
                             graph = embedding.graph_, 
                             n_components = embedding.n_components, 
                             initial_alpha = embedding.learning_rate, 
                             a = embedding._a, 
                             b = embedding._b, 
                             gamma = embedding.repulsion_strength,
                             negative_sample_rate = embedding.negative_sample_rate,
                             n_epochs = embedding.n_epochs,
                             init = embedding.embedding_,
                             random_state = check_random_state(embedding.random_state),
                             metric = embedding.metric,
                             metric_kwds = embedding.metric_kwds,
                             densmap = embedding.densmap,
                             densmap_kwds = embedding._densmap_kwds,
                             output_dens = embedding.output_dens,
                             verbose = embedding.verbose )

def t_SNE_similarity_matrix(perplexity, X):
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

    P = _joint_probabilities_nn(distances_nn, perplexity, 0)
    return P

def t_SNE_mapping(X, P):
    TSNE_p(n_components=2, perplexity=15, probabilities=P).fit_transform(X)

def rel_metrics(P, y):
    rm = RelationshipMetric(P, y)
    rm.get_precision()
    rm.get_recall()

def run_experiments():
    results = []
    datasets =['bank', 'breastcancer', 'cifar10', 'cnae9', 'coil20', 'digits', 'epileptic', 'fashion_mnist',
                    'fmd', 'har', 'hatespeech', 'hiva', 'imdb', 'iris', 'orl', 'secom', 'seismic', 'sentiment',
                    'sms', 'spambase', 'svhn', 'wine', '19k_fourier']
    perplexities = [10, 20, 30, 40, 50, 100, 200, 300, 400, 500, 600]
    n_iter = 5
    
   
    for dataset in datasets:
        X, y = load_data('data', dataset)
        y = LabelEncoder().fit_transform(y)
        X = MinMaxScaler().fit_transform(X)
        techniques = ['UMAP','TSNE']

        for perplexity in perplexities:
            for i in range(n_iter):
                print(f"start iteration: {i}")
                if perplexity >= len(X):
                    continue
                
                print(dataset, perplexity)
                for technique in techniques:
                    #get similarity matrix
                    if technique == 'TSNE':
                        sim = t_SNE_similarity_matrix(perplexity, X)
                    if technique == 'UMAP':
                        sim, embedding = umap_similarity_matrix(perplexity, X)
                    
                    #mapping phase
                    if technique == 'TSNE':
                        start_time_mapping = timeit.default_timer()
                        t_SNE_mapping(X, sim)
                        elapsed_time_mapping = timeit.default_timer() - start_time_mapping
                    
                    if technique == 'UMAP':
                        start_time_mapping = timeit.default_timer()
                        umap_mapping(X, embedding)
                        elapsed_time_mapping = timeit.default_timer() - start_time_mapping
                        

                    start_time_metrics = timeit.default_timer()
                    #cProfile.runctx('rel_metrics(sim, y)', globals(), locals(), sort='tottime')
                    rel_metrics(sim, y)
                    elapsed_time_metrics = timeit.default_timer() - start_time_metrics

                    results.append({
                            'dataset':dataset,
                            'technique':technique,
                            'perplexity' : perplexity,
                            'elapsed_time_mapping':elapsed_time_mapping,
                            'elapsed_time_metrics':elapsed_time_metrics,
                            'i' : i
                    })
       

    df = pd.DataFrame(results)
    df.to_csv('runtime2.csv', index=False)


if __name__ == "__main__":
   run_experiments()