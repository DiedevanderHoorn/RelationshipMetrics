import os
import umap
from utils import load_data
from generate_paper_results.metrics import normalized_stress, metric_shepard_diagram_correlation
from zadu.measures import *
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import json
import csv
import numpy as np
import pandas as pd
from RelationshipMetrics import RelationshipMetric
from utils import generate_similarity_matrix
from sklearn.manifold import TSNE
from generate_paper_results.estimating_perplexity import score_per_class
from scipy import spatial

def calculate_metrics(X, y, X_embedded, perplexity):
    trustworthiness, continuity = trustworthiness_continuity.measure(X, X_embedded, k=perplexity).values()
    l_trustworthiness, l_continuity = label_trustworthiness_and_continuity.measure(X, X_embedded, y).values()
    neighb_hit = list(neighborhood_hit.measure(X_embedded, y, k=perplexity).values())[0]
    silhouette = internal_validation_measure.silhouette_score(X_embedded, y)
    steadiness, cohesiveness = steadiness_cohesiveness.measure(X, X_embedded).values()
    dsc = list(distance_consistency.measure(X_embedded, y).values())[0]

    D_high_list = spatial.distance.pdist(X, "euclidean")
    D_low_list = spatial.distance.pdist(X_embedded, "euclidean")
    D_low = spatial.distance.squareform(D_low_list)
    D_high = spatial.distance.squareform(D_high_list)
    shepard_goodness = metric_shepard_diagram_correlation(D_high_list, D_low_list)
    scale_norm_stress = normalized_stress(D_high, D_low)
   
    return [dsc, silhouette, steadiness, cohesiveness, scale_norm_stress, trustworthiness, continuity, neighb_hit, shepard_goodness, l_trustworthiness, l_continuity]

if __name__ == "__main__":
    max_perplexity = 500
    min_perplexity = 5
    increment = 10
    perplexities = list(range(min_perplexity, max_perplexity, increment))

    techniques = ['t-SNE', 'UMAP']
    
    if not os.path.exists('generate_paper_results/results_full.csv'):
        with open('generate_paper_results/results_full.csv', 'w', newline='') as outcsv:
            writer = csv.writer(outcsv)
            writer.writerow(["dataset",
                            "technique",
                            "perp",
                            "dsc", 
                            "silhouette", 
                            "steadiness", 
                            "cohesiveness", 
                            "scale_norm_stress", 
                            "trustworthiness", 
                            "continuity", 
                            "neighb_hit", 
                            "shepard_goodness", 
                            "l_trustworthiness", 
                            "l_continuity",
                            "f1_score", 
                            "f025_score",
                            "precision",
                            "recall"]
                                        )

    shouldcontinue = not os.path.exists('generate_paper_results/lastrow.txt')
    #MAKE SURE TO DOWNLOAD ALL EXTRA DATASETS FIRST FROM: https://mespadoto.github.io/proj-quant-eval/post/datasets/
    #datasets = ['breastcancer', 'coil20', 'digits', 'iris', 'wine'] #for wellsep.csv
    datasets = ['bank', 'breastcancer', 'cifar10', 'cnae9', 'coil20', 'digits', 'epileptic', 'fashion_mnist', 'fmd', 'har', 'hatespeech', 'hiva', 'imdb',
                'iris', 'orl', 'secom', 'seismic', 'sentiment', 'sms', 'spambase', 'svhn', 'wine']
    datasets = ['breastcancer', 'iris', 'har', 'wine']
    df = pd.read_csv('generate_paper_results/results_full.csv')
    extra_rows = True
    for dataset in datasets:
        print(dataset)
        X, y = load_data('data', dataset)
        X = MinMaxScaler().fit_transform(X)
        y = LabelEncoder().fit_transform(y)
        for technique in techniques:
            for perp in perplexities:
                if perp > len(X):
                    break
                if not shouldcontinue:
                    with open('generate_paper_results/lastrow.txt', 'r') as file:
                        if file.read() == f"{dataset} {technique} {perp}":
                            shouldcontinue = True

                if technique == "UMAP":
                    mapper = umap.UMAP(
                        n_neighbors=perp,
                        n_components=2,
                        metric='euclidean',
                        random_state=42,
                        n_jobs = 1
                        )
                    X_embedded = mapper.fit_transform(X)
                    sim = mapper.graph_ 
                
                if technique == "t-SNE":
                    X_embedded = TSNE(perplexity=perp, random_state=42).fit_transform(X)
                    sim = generate_similarity_matrix(X, perp, 't-SNE')
                   
                res = calculate_metrics(X, y, X_embedded, perp)
                
                rm = RelationshipMetric(sim, y)
                recall_pp = rm.get_recall(alpha=0.25)
                precision_pp = rm.get_precision()
                
                precision = np.divide(np.sum(score_per_class(precision_pp, y)), len(np.unique(y)))
                recall = np.divide(np.sum(score_per_class(recall_pp, y)), len(np.unique(y)))
                f_score = rm.f_score_weight(precision_pp, recall_pp, y)
                f025_score = rm.f_score_weight(precision_pp, recall_pp, y, 0.25)
                    
                with open('generate_paper_results/results_full.csv', 'a', newline='') as outcsv:
                    writer = csv.writer(outcsv)
                    writer.writerow([dataset, technique, perp] + res + [f_score, f025_score, precision, recall])
                with open('generate_paper_results/lastrow.txt', 'w') as file:
                    file.write(f"{dataset} {technique} {perp}")
