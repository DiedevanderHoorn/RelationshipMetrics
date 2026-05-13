from utils import load_data, generate_similarity_matrix, create_graph
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from RelationshipMetrics import RelationshipMetric
import networkx as nx
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import umap
import numpy as np
import seaborn as sns

""" Settings used to make artificial datasets: """
#dataset1: 2x well-separated clusters, 50, 50
# class_sizes = [50, 50]
# covariances = [[[1,0], [0,1]], [[1, 0], [0, 1]]]
# centers = [(0, 0), (10, 0)]

# #dataset2: clusters with different cluster sizes
# class_sizes = [50, 50]
# covariances = [[[10,0], [0,10]], [[1, 0], [0, 1]]]
# centers = [(-10, 0), (10, 0)]

# #betweenclusterdistances: distances between clusters
# class_sizes = [50, 50, 50]
# centers = [(20,0), (-10, 0), (-20, 0)]
# covariances = [
#     [[1, 0], [0, 1]],
#     [[1, 0], [0, 1]],
#     [[1, 0], [0, 1]]
#     ]

###### CODE TO GENERATE ALL PROJECTIONS (INCLUDING SUPP MAT) ######################################################################################

def make_square(ax):
    a, b = ax.get_ylim()
    c, d = ax.get_xlim()

    span = max((d-c), (b-a))
    a_new = (a - (span - (b - a))/2)
    b_new = (b + (span - (b - a))/2)
    c_new = (c - (span - (d - c))/2)
    d_new = (d + (span - (d - c))/2)

    ax.set_xlim(c_new, d_new)
    ax.set_ylim(a_new, b_new)


datasets =  ['dataset1', 'dataset2', 'betweenclusterdistances'] #betweenclusterdistances + t-SNE is shown in paper, rest in supp. mat.
techniques =['t-SNE', 'UMAP']

for technique in techniques:
    for dataset in datasets:
        X, y = load_data('artificial_data', dataset)
        perplexities = [2, 5, 30, 37, 50, 68, 80, 99]

        graph_dict = {}
        layout_dict = {}
        prec_dict = {}
        rec_comp_dict = {}
        rec_edge_dict = {}

        norm = mcolors.Normalize(vmin=0, vmax=1)
        cmap = cm.get_cmap('viridis')

        if len(X) > 100:
            perplexities.append(149)

        for perp in perplexities:
            if technique == "t-SNE":
                X_embedded = TSNE(perplexity=perp, init='random', method='exact', random_state=42).fit_transform(X)
            if technique == "UMAP":
                X_embedded = umap.UMAP(n_neighbors=perp, random_state = 42).fit_transform(X)
            layout = {i: coord for i, coord in enumerate(X_embedded)}
            layout_dict[perp] = layout

            similarity_matrix = generate_similarity_matrix(X, perp, technique, 'exact')
            g = create_graph(similarity_matrix, y)
            graph_dict[perp] = g

            rm = RelationshipMetric(similarity_matrix, y)
            precision_pp = rm.get_precision()
            recall_comp_pp = rm.get_recall(alpha = 0)
            recall_edge_pp = rm.get_recall(alpha = 1)
            prec_dict[perp] = precision_pp
            rec_comp_dict[perp] = recall_comp_pp
            rec_edge_dict[perp] = recall_edge_pp

        fig, axs = plt.subplots(4, len(perplexities) + 2,
                                figsize=((len(perplexities) + 1) * 4, 16),
                            gridspec_kw=dict(width_ratios=[1] + [1]*len(perplexities) + [0.05], wspace=0.1, hspace=0.2))

        # Class colors (consistent across all)
        unique_labels = sorted(set(y))
        palette = plt.get_cmap("Set3").colors
        selected_colors = [palette[4], palette[5], palette[7]]
        label_to_color = {label: selected_colors[i] for i, label in enumerate(unique_labels)}
        class_colors = [label_to_color[label] for label in y]

        row_labels = ['Original Data', 'Precision', r'Recall ($\alpha=0$)', r'Recall ($\alpha=1$)']
        score_dicts = [None, prec_dict, rec_comp_dict, rec_edge_dict]

        # Plot original data
        ax_orig = axs[0, 0]
        ax_orig.scatter(X[:, 0], X[:, 1], c=class_colors, s=50, edgecolors='white')
        ax_orig.set_title("Original Data", fontsize=20)
        ax_orig.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        ax_orig.set_frame_on(False)
        make_square(ax_orig)

        # Column headers for each perplexity
        for col_idx, perp in enumerate(perplexities, start=1):
            axs[0, col_idx].set_title(f"Perplexity {perp}", fontsize=20)

        # Plot perplexity-dependent columns
        for col_idx, perp in enumerate(perplexities, start=1):
            layout = layout_dict[perp]
            G = graph_dict[perp]

            # Row 0: class-colored nodes with edges
            ax = axs[0, col_idx]
            nx.draw(
                G,
                pos=layout,
                ax=ax,
                node_color=class_colors,
                edge_color='lightgrey',
                node_size=50,
                linewidths=0.5,
                with_labels=False
            )
            ax.collections[0].set_edgecolor('white')
            make_square(ax)

            # Row 1–3: precision/recall scores
            for row_idx, score_dict in enumerate(score_dicts[1:], start=1):
                ax = axs[row_idx, col_idx]
                scores = score_dict[perp]
                node_colors = [cmap(norm(v)) for v in scores]

                nx.draw(
                    G,
                    pos=layout,
                    ax=ax,
                    node_color=node_colors,
                    edge_color='lightgrey',
                    node_size=40,
                    linewidths=0.5,
                    with_labels=False
                )
                ax.collections[0].set_edgecolor('white')
                make_square(ax)

        # Y-axis row labels
        for row_idx, label in enumerate(row_labels[1:], start=1):
            axs[row_idx, 0].text(0.5, 0.5, label, ha='center', va='center', fontsize=14, rotation=90, transform=axs[row_idx, 0].transAxes)
            axs[row_idx, 0].set_axis_off()

        score_labels = ['Precision', r'Recall ($\alpha=0$)', r'Recall ($\alpha=1$)']
        for i, label in enumerate(score_labels, start=1):
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = plt.colorbar(sm, cax=axs[i, -1], orientation='vertical')
            axs[i, -1].set_ylabel(label, rotation=270, labelpad=15, fontsize=16)
            axs[i, -1].yaxis.set_label_position('left')
            axs[i, -1].tick_params(labelsize=15)

        # === Hide colorbar in first row ===
        axs[0, -1].axis('off')

        plt.subplots_adjust(left=0.06, right=0.9, top=0.9, bottom=0.05)
        plt.savefig(f'generate_paper_results/results/revisiting_perp_{technique}_{dataset}')

###### CODE TO GENERATE LINE CHARTS ######################################################################################

X,y = load_data('artificial_data', 'betweenclusterdistances')
avg_precision = dict()
avg_recall_a0 = dict()
avg_recall_a1 = dict()
f_score_a0 = dict()
f_score_a1 = dict()

for perp in range(2, 150):
    similarity_matrix = generate_similarity_matrix(X, perp, 't-SNE', 'exact')
    rm = RelationshipMetric(similarity_matrix, y)
    precision_pp = rm.get_precision()
    recall_comp_pp = rm.get_recall(alpha = 0)
    recall_edge_pp = rm.get_recall(alpha = 1)
    avg_precision[perp] = np.mean(precision_pp)
    avg_recall_a0[perp] = np.mean(recall_comp_pp)
    avg_recall_a1[perp] = np.mean(recall_edge_pp)
    f_score_a0[perp] = rm.f_score_weight(precision_pp, recall_comp_pp, y, option='global')
    f_score_a1[perp] = rm.f_score_weight(precision_pp, recall_edge_pp, y, option='global')

for linechart in ['recall', 'precision', 'fscores']:
    plt.rcParams['text.usetex'] = False
    ticklist = []
    palette = sns.color_palette("colorblind", n_colors=10)
    perplexities = list(avg_precision.keys())

    if linechart == 'precision':
        plt.plot(perplexities, list(avg_precision.values()), label='precision', c=palette[0], linestyle="--", linewidth=2)
        plt.vlines(2, 0 ,1, colors='gray', linestyle=(0, (1, 1)) )
        plt.vlines(80, 0 ,0.92, colors='gray', linestyle=(0, (1, 1)) )
        plt.vlines(149, 0 ,0.38, colors='gray', linestyle=(0, (1, 1)) )
        ticklist.extend([2, 80, 68, 149])
    if linechart == 'recall':
        plt.plot(perplexities, list(avg_recall_a0.values()), label=r'recall ($\alpha = 0$)', linestyle='--', c=palette[1], linewidth=2)
        plt.plot(perplexities, list(avg_recall_a1.values()), label=r'recall, ($\alpha = 1$)', linestyle='--', c=palette[2], linewidth=2)
        plt.vlines(37, 0 ,0.68, colors='gray', linestyle=(0, (1, 1)) )
        plt.vlines(5, 0 ,1, colors='gray', linestyle=(0, (1, 1)) )
        ticklist.extend([5, 37, 68])
    if linechart == 'fscores':
        plt.vlines(5, 0,1, colors='gray', linestyle=(0, (1, 1)) )
        plt.plot(perplexities, list(f_score_a0.values()), label=r'f-score ($\alpha = 0$)', linestyle='--', c=palette[3], linewidth=2)
        plt.plot(perplexities, list(f_score_a1.values()), label=r'f-score ($\alpha = 1$)', linestyle='--', c=palette[4], linewidth=2)
        plt.vlines(149, 0 ,0.54, colors='gray', linestyle=(0, (1, 1)) )
        ticklist.extend([5, 68, 149])
    
    plt.vlines(68, 0 ,1, colors='gray', linestyle=(0, (1, 1)) )
    plt.legend()
    plt.xticks(ticklist)
    plt.xlabel('Perplexity')
    plt.ylabel('Score')
    plt.ylim(0, 1.1)
    ax = plt.gca()  
    ax.spines['right'].set_visible(False)  
    ax.spines['top'].set_visible(False)  
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams.update({'font.size': 18})
    plt.savefig(f"results/revisiting_perp_linechart_{linechart}.png", dpi=300)
