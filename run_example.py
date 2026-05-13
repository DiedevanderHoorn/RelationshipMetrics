from sklearn.datasets import load_wine
from sklearn.preprocessing import MinMaxScaler
from RelationshipMetrics import RelationshipMetric
import umap
import matplotlib.pyplot as plt
import numpy as np
from utils import generate_similarity_matrix
import argparse
from sklearn.manifold import TSNE
import matplotlib.patches as mpatches
from utils import load_data, parse_input, check_inputs
from bayes_opt import BayesianOptimization
from datetime import timedelta
from timeit import default_timer as timer

def f_score_optimization_bayesian(X, y, min_range, max_range, alpha = 0.5, beta=0.5, option='global', class_index=None, technique='t-SNE'):
    """
    Returns an integer that is a good estimate for neighborhood parameter (e.g. perplexity or number of neighbors), based on Bayesian Optimization of the f-score.
    
    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input dataset.
    y: array-like of shape (n_samples)
        Labels to be used in calculating precision and recall.
    min_range: int
        Minimum value for the neighborhood parameter.
    max_range: int
        Maximum value for the neighborhood parameter.
    alpha: float, default = 0.5
        Value to be used in calculating recall, determines how dense the expected clusters should be.
    beta: float, default = 0.5
        Value to be used in balancing precision and recall in the f-score.
    option: str, default = 'global'
        When setting this value to global, a global best estimate is found, while class requires class_index to be set, and focuses on finding a good value for a specific class.
    class_index: int, optional
        The index of the class that the estimate should be focused on, only used when option is set to class.
    technique: str, default = 't-SNE'
        Which DR to use, currently the options are 'UMAP' or 't-SNE'.

    
    Returns
    ---------
    int
        The estimated value.
    
    """
    start = timer()

    def cost_f_score(n_neighbors):
        similarity_matrix = generate_similarity_matrix(X, n_neighbors, technique)
        rm = RelationshipMetric(similarity_matrix, y)
        prec_pp = rm.get_precision()
        rec_pp = rm.get_recall(alpha=alpha)
        return rm.f_score_weight(prec_pp, rec_pp, y, beta=beta, option=option, class_index=class_index)
    
    pbounds = {'n_neighbors' : (min_range, max_range)}

    optimizer = BayesianOptimization(
        f = cost_f_score,
        pbounds = pbounds,
        verbose=2,
        random_state=1
    )

    optimizer.maximize(
        init_points = 5,
        n_iter = 10
    )

    print(f"Bayesian optimization found {int(optimizer.max['params']['n_neighbors'])} as value for the neighborhood parameter, with f-score {optimizer.max['target']:.4f}.")

    end = timer()
    print('Bayesian optimization took {0} to execute'.format(timedelta(seconds=end - start)))
    return int(optimizer.max['params']['n_neighbors'])

def plot_scatterplots(X, prec_pp, rec_pp, y, technique, n_neighbors):
    if technique == 't-SNE':
        X_embedded = TSNE(perplexity=n_neighbors, random_state=42).fit_transform(X)

    if technique == 'UMAP':
        X_embedded = umap.UMAP(n_neighbors = n_neighbors, random_state=42).fit_transform(X)
    
    fig, axes = plt.subplots(1, 3, figsize = (18,5))

    scatter = axes[0].scatter(X_embedded[:,0], X_embedded[:,1], c=y, cmap='tab10')
    axes[0].set_title('Colored by Class')
    handles = [mpatches.Patch(color=scatter.cmap(scatter.norm(cls)), label=f"Class {cls}")
           for cls in np.unique(y)]
    axes[0].legend(handles=handles)

    axes[1].scatter(X_embedded[:,0], X_embedded[:,1], c=prec_pp, cmap='viridis', vmin=0, vmax=1)
    axes[1].set_title('Precision')

    sc2 = axes[2].scatter(X_embedded[:,0], X_embedded[:,1], c=rec_pp, cmap='viridis', vmin=0, vmax=1)
    fig.colorbar(sc2, ax=axes[2])
    axes[2].set_title('Recall')

    # Remove axes, ticks, and labels
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_frame_on(False)

    plt.tight_layout()
    plt.show()

def calculate_metrics(similarity_matrix, y, alpha, beta):
    rm = RelationshipMetric(similarity_matrix, y)
    prec_pp = rm.get_precision()
    rec_pp = rm.get_recall(alpha=alpha)
    f_score_global = rm.f_score_weight(prec_pp, rec_pp, y, beta=beta, option='global')

    classes = np.unique(y)

    print("----------------------------------")
    print(f"Global F-score: {f_score_global:.4f}")
   
    print("\n--- Scores Per Class ---")
    for c in classes:
        # Mask for points in class c
        mask = (y == c)

        prec_class = np.mean(prec_pp[mask])
        rec_class = np.mean(rec_pp[mask])
        f_score_class = rm.f_score_weight(prec_pp, rec_pp, y, beta=beta, option='class', class_index=c)

        print(f"Class {c}:")
        print(f"Precision: {prec_class:.4f}")
        print(f"Recall (α={alpha}): {rec_class:.4f}")
        print(f"F-score(β={beta}): {f_score_class:.4f}")
    
    return prec_pp, rec_pp

if __name__ == "__main__":
    n_neighbors, technique, show, alpha, beta, dataset, estimate, cl = parse_input()

    X, y = load_data('data', dataset)
    X = MinMaxScaler().fit_transform(X)

    check_inputs(n_neighbors, alpha, beta, len(X))

    if estimate:
        if cl is not None:
            option = 'class'
        else:
            option = 'global'
        n_neighbors = f_score_optimization_bayesian(X, y, 5, len(X)-1, alpha=alpha, beta=beta, option=option, class_index=cl, technique=technique)

    
    similarity_matrix = generate_similarity_matrix(X, n_neighbors, technique)
    prec_pp, rec_pp = calculate_metrics(similarity_matrix, y, alpha, beta)
   
    if show:
        plot_scatterplots(X, prec_pp, rec_pp, y, technique, n_neighbors) #for illustrative purposes: for consistency it is better to make sure you use the same graph for the metrics as for the embedding to avoid any randomness
    