from timeit import default_timer as timer
from datetime import timedelta
from bayes_opt import BayesianOptimization
from RelationshipMetrics import RelationshipMetric
from utils import generate_similarity_matrix, load_data, store_projection, load_embedding
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
import seaborn as sns

def f_score_optimization_bayesian(X, y, min_range, max_range, alpha, beta, technique, option, class_index=None):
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
    print('Bayesian optimization took {0} to executes'.format(timedelta(seconds=end - start)))
    return optimizer.max

def score_per_class(score_pp, y):
        sums = np.bincount(y, weights=score_pp)
        counts = np.bincount(y)
        return np.divide(sums, counts, out=np.zeros_like(sums), where=counts!=0)

if __name__ == "__main__":
    X, y = load_data('data', '19k_fourier') #data is already normalized
    y = LabelEncoder().fit_transform(y)

    # Results may vary slightly due to numerical precision, floating-point arithmetic, and differences in software or hardware execution.
    #global_optimum = f_score_optimization_bayesian(X,y,2,1000, 0.0, 1.0, 't-SNE', 'global')
        
    #for alpha in [0, 0.5]:
    #   class_optimum = f_score_optimization_bayesian(X,y,2, 5000, alpha, 1.0, 't-SNE', option='class', class_index=0)


    for perp in [30,606, 1331, 4609]:  #perplexities from the paper (30 is only in supp material), may adapt to what comes out of the optimization process
        #path = f"generate_paper_results/results/19k_fourier/t-SNE/{perp}/19k_fourier_t-SNE_{perp}_embedding.json"
            
        #if not os.path.exists(f"generate_paper_results/results/19k_fourier/t-SNE/{perp}"):
        #    os.makedirs(f"generate_paper_results/results/19k_fourier/t-SNE/{perp}")
        #if not os.path.exists(path):
        X_embedded = TSNE(perplexity=perp, random_state=42).fit_transform(X)
            #store_projection(X_embedded, path)
        #X_embedded = load_embedding(path)

        similarity_matrix = generate_similarity_matrix(X, perp, 't-SNE')
        rm = RelationshipMetric(similarity_matrix, y)
        precision_pp = rm.get_precision()
        recall_pp = rm.get_recall(alpha=0.0)
        recall_pp_05 = rm.get_recall(alpha=0.5)

        F_score_class = rm.f_score_weight(precision_pp, recall_pp, y, beta=1, option='class')



        for coloring in ['cl', 'recall', 'recall_05', 'precision', 'fscore']:
            fig, ax = plt.subplots(figsize=(5,5))
            if coloring == 'fscore':
                c = [F_score_class[i] for i in y]
                label = r'$f_1-score$'
            if coloring == 'recall':
                c = [score_per_class(recall_pp, y)[i] for i in y]
                label = r'$recall (\alpha = 0)$'
            if coloring == 'recall_05':
                c = [score_per_class(recall_pp_05, y)[i] for i in y]
                label = r'$recall (\alpha = 0.5)$'
            if coloring == 'precision':
                c = [score_per_class(precision_pp, y)[i] for i in y]
                label = r'$precision$'
            if coloring == 'cl':
                c = y
                colorblind_palette = sns.color_palette("Set3", n_colors=12)
                selected_colors = [colorblind_palette[3], colorblind_palette[2], colorblind_palette[4], colorblind_palette[0], colorblind_palette[5], colorblind_palette[7], colorblind_palette[8], colorblind_palette[9]]
                color_map = {i: color for i, color in enumerate(selected_colors)}
                colors = [color_map[int(i)] for i in y]
                im = ax.scatter(X_embedded[:,0], X_embedded[:,1], c=colors, s=6, linewidths=0.2, edgecolors='white')
            else:
                im = ax.scatter(X_embedded[:,0], X_embedded[:,1], c=c, cmap='viridis', vmin=0, vmax=1, s=6, linewidths=0.2, edgecolors='white')
                b = fig.colorbar(im, label=label, orientation='horizontal', ax=ax)
                b.set_label(label, fontsize = 12)
                b.outline.set_visible(False)
                b.ax.tick_params(labelsize = 10)
            ax.set_axis_off()
            
            for spine in ax.spines.values():
                    spine.set_visible(False)

            

            plt.rcParams['figure.dpi'] = 300
            plt.savefig(f'generate_paper_results/results/estimating_perp_{coloring}_{perp}')
            plt.close(fig)