from utils import load_data
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import matplotlib.pyplot as plt
from collections import defaultdict
import numpy as np
from RelationshipMetrics import RelationshipMetric
import seaborn as sns
import umap
from sklearn.mixture import GaussianMixture

from collections import defaultdict
def fp_array_to_dict(fp_2d_array, y):
    n_instances = fp_2d_array.shape[0]
    instance_fp_dict = []

    for i in range(n_instances):
        fp_contrib = defaultdict(float)
        for j, fp_val in enumerate(fp_2d_array[i]):
            if fp_val > 0:
                contributor_label = j
                fp_contrib[contributor_label] += fp_val
        instance_fp_dict.append(dict(fp_contrib))

    return instance_fp_dict

def class_barcharts(perplexities, y, prec_dict_pp, rec_dict_pp, fp_norm_dict_pp, color_dict):
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(11,4), squeeze=False)
    
    for j, perp in enumerate(perplexities):
            class_FP = {i: defaultdict(float) for i in range(len(np.unique(y)))}
            class_count = defaultdict(int)

            FP_list_normalized = fp_norm_dict_pp[perp]

            for fp_dict, true_label in zip(FP_list_normalized, y):
                for FP_label, false_positive in fp_dict.items():
                    class_FP[true_label][FP_label] += false_positive
                class_count[true_label] += 1

            class_FP_avg = defaultdict(dict)
            for true_label, fp_dict in class_FP.items():
                for FP_label, total_fp in fp_dict.items():
                    class_FP_avg[true_label][FP_label] = total_fp / class_count[true_label]

            precision_pp = np.array(prec_dict_pp[perp])
            recall_pp = np.array(rec_dict_pp[perp])
            class_averages_precision = {}
            class_averages_recall = {}

            for label in np.unique(y):
                class_scores = precision_pp[y == label]
                class_averages_precision[label] = np.mean(class_scores)

                class_scores_recall = recall_pp[y==label]
                class_averages_recall[label] = np.mean(class_scores_recall)
            
            classes = np.unique(y)
            bar_positions = np.arange(len(classes))
            bar_width = 0.75

            fs = 15
            if len(np.unique(y)) == 3:
                fs = 20

            for i, class_ in enumerate(classes):
                printed = False
                precision = class_averages_precision[class_]
                recall = class_averages_recall[class_]
                false_positives = class_FP_avg[class_]

                ax = axes[0, 0]
                ax.bar(bar_positions[i], precision, bar_width, color=color_dict[int(class_)], edgecolor='white', linewidth=0.5)

                
                x_center = bar_positions[i]
                half_width = bar_width / 2

                ax.plot(
                    [x_center - half_width, x_center + half_width],
                    [precision, precision],
                    color='black',
                    linewidth=0.5,
                    solid_capstyle='butt'
                )


                ax.text(bar_positions[i], precision / 2, f'{precision:.2f}'.lstrip("0"),
                            ha='center', va='center', color='white', fontsize=fs)
               
                axes[0, 1].bar(bar_positions[i], recall, bar_width, color=color_dict[int(class_)], edgecolor='white', linewidth = 0.5)
                axes[0, 1].text(bar_positions[i], recall / 2, f'{recall:.2f}'.lstrip("0"),
                            ha='center', va='center', color='white', fontsize=fs)

                bottom = precision
                min_display_threshold = 0.05
                outside_label_offset_x = 0.4

                for label, fp_value in false_positives.items():
                    ax = axes[0, 0]
                    ax.bar(bar_positions[i], fp_value, bar_width, bottom=bottom, 
                        color=color_dict[int(label)], edgecolor='white', linewidth=0.5)
                    
                   # Determine label text and whether to show it
                    if fp_value > min_display_threshold:
                        label_text = f'{fp_value:.2f}'.lstrip("0")
                        show_label = True
                    #elif fp_value < min_display_threshold and fp_value > 0.001 and printed is False:
                        #printed = True
                        #show_label = True
                        #label_text = "*"
                    else:
                        show_label = False

                    # Show label if needed 
                    if show_label:
                        if fp_value > 0.019:
                            ax.text(bar_positions[i], bottom + fp_value / 2, label_text,
                                    ha='center', va='center', color='white', fontsize=fs)
                        else:
                            ax.text(bar_positions[i] + outside_label_offset_x, bottom + fp_value / 2, label_text,
                                    ha='left', va='center', color='black', fontsize=fs)

                    bottom += fp_value


            axes[0,j].set_title(f'Precision', fontsize = 14)
            axes[0,1].set_title(r'Recall ($\alpha=0.25$)', fontsize = 14)

            for class_ in classes:
                axes[0,1].bar(0, 0, color=color_dict[int(class_)], label=f'Class {class_}')
                axes[0,1].legend(bbox_to_anchor=(0.8, 1), loc='upper left', fontsize=13, frameon=False)

            for ax in axes.flatten():
                ax.set_ylim(0, 1.01)
                ax.set_xticks(bar_positions)
                ax.tick_params(axis='y', labelsize=12)
                ax.set_xticklabels([f'{class_}' for class_ in classes])
                ax.spines[['right', 'top']].set_visible(False)
    plt.rcParams['figure.dpi'] = 300
    return fig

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

def draw_scatterplot(X_embedded, y, color_dict):
    fig, ax = plt.subplots(figsize=(5,5))
    color_list = [color_dict[cl] for cl in y]
    plt.scatter(X_embedded[:,0], X_embedded[:,1], c=color_list, s=50, edgecolors='white')
    ax.set_axis_off()
    make_square(ax)
    return fig


if __name__ == "__main__":
    X, y = load_data('data', 'har')
    X = MinMaxScaler().fit_transform(X)
    y = LabelEncoder().fit_transform(y)

    prec_dict = dict()
    recall_dict = dict()
    fp_dict = dict()

    mapper1 = umap.UMAP(
    n_neighbors=15,
    n_components=2,
    metric='euclidean',
    random_state=42,
    n_jobs = 1
    )

    X_embedded = mapper1.fit_transform(X)
    sim = mapper1.graph_ 

    rm = RelationshipMetric(sim, y)
    recall_dict[15] = rm.get_recall(alpha=0.25)
    prec_dict[15] = rm.get_precision()
    fp_dict[15] = fp_array_to_dict(rm.fp_pp_normalized, y)

    colorblind_palette = sns.color_palette("Set3", n_colors=12)
    selected_colors = [colorblind_palette[4], colorblind_palette[5], colorblind_palette[0], colorblind_palette[3], colorblind_palette[2], colorblind_palette[9]]
    color_map = {i: color for i, color in enumerate(selected_colors)}

    barchart_original = class_barcharts([15], y, prec_dict, recall_dict, fp_dict, color_map)
    barchart_original.savefig("generate_paper_results/results/barchart_UMAP", dpi=300)
    
    scatterplot_original = draw_scatterplot(X_embedded, y, color_map)
    scatterplot_original.savefig("generate_paper_results/results/scatterplot_UMAP", dpi=300)

    gaussian_model = GaussianMixture(n_components=3, random_state=42)
    pred = gaussian_model.fit_predict(X)
    pred = LabelEncoder().fit_transform(pred)

    gmm_prec_pp = dict()
    gmm_rec_pp = dict()
    gmm_fp_pp = dict()
    rm_gmm = RelationshipMetric(sim, pred)
    gmm_prec_pp[15] = rm_gmm.get_precision()
    gmm_rec_pp[15] = rm_gmm.get_recall(alpha=0.25)
    gmm_fp_pp[15] = fp_array_to_dict(rm_gmm.fp_pp_normalized, pred)

    gmm_colormap = dict(list(color_map.items())[:3])

    barchart_gmm = class_barcharts([15], pred, gmm_prec_pp, gmm_rec_pp, gmm_fp_pp, gmm_colormap)
    barchart_gmm.savefig("generate_paper_results/results/barchart_UMAP_gmm", dpi=300)
    scatterplot_gmm = draw_scatterplot(X_embedded, pred, gmm_colormap)
    scatterplot_gmm.savefig("generate_paper_results/results/scatterplot_UMAP_gmm", dpi=300)
