from utils import load_data, load_embedding
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import umap
from RelationshipMetrics import RelationshipMetric
from sklearn.metrics import silhouette_samples
from matplotlib.colors import LinearSegmentedColormap

dataset = '19k_fourier'
technique = 'UMAP'

X, y = load_data('data', dataset)
y = LabelEncoder().fit_transform(y)

perp = 15
path = f"generate_paper_results/19k_fourier_UMAP_{perp}_embedding.json"
width = [1] * 3 + [0.05]
fig, axs = plt.subplots(2,4, figsize=(15,8),  gridspec_kw={'width_ratios' : width})
axs = axs.flatten()

mapper1 = umap.UMAP(
    n_neighbors=15,
    n_components=2,
    metric='euclidean',
    random_state=15,
    n_jobs = 1
)

mapper2 = umap.UMAP(
    n_neighbors=15,
    n_components=2,
    metric='euclidean',
    random_state=2,
    n_jobs = 1
)

X_embedded2 = mapper2.fit_transform(X)
X_embedded = mapper1.fit_transform(X)
similarity_matrix = mapper1.graph_ #to see prec/rec for the other projection swap mapper1 for mapper2 here and in the lines above

silhouette_scores_pp1 = silhouette_samples(X_embedded, y)
silhouette_scores_pp2 = silhouette_samples(X_embedded2, y)

rm = RelationshipMetric(similarity_matrix, y)
prec_pp = rm.get_precision()
rec_pp = rm.get_recall(alpha = 0)

sorted_indices = np.argsort(np.array(prec_pp))[::-1]
x_sorted = X_embedded[:,0][sorted_indices]
y_sorted = X_embedded[:,1][sorted_indices]
labels_sorted = y[sorted_indices]
prec_scores = np.array(prec_pp)[sorted_indices]
rec_scores_component = np.array(rec_pp)[sorted_indices]

colorblind_palette = sns.color_palette("Set3", n_colors=12)
selected_colors = [colorblind_palette[3], colorblind_palette[2], colorblind_palette[4], colorblind_palette[0], colorblind_palette[5], colorblind_palette[7], colorblind_palette[8], colorblind_palette[9]]
color_map = {i: color for i, color in enumerate(selected_colors)}
color_list = [color_map[cl] for cl in labels_sorted]
scatter = axs[0].scatter(x_sorted, y_sorted, c=color_list, s=10, linewidths = 0.2, edgecolors='white')
color_list2 = [color_map[cl] for cl in y]
axs[4].scatter(X_embedded2[:,0], X_embedded2[:,1], c=color_list2, s=10, linewidths = 0.2, edgecolors='white')

im = axs[1].scatter(x_sorted, y_sorted, c=list(prec_scores), vmin=0, vmax=1, s=10, linewidths = 0.2, edgecolors='white')
axs[1].set_title("Colored on precision", fontsize = 15, style='italic')
axs[2].scatter(x_sorted,y_sorted, c=list(rec_scores_component), vmin=0, vmax=1, s=10, linewidths = 0.2, edgecolors='white')
axs[2].set_title(r"Colored on recall ($\alpha = 0$)", fontsize = 15, style='italic')


cmap = LinearSegmentedColormap.from_list('Random gradient 6806', (
    # Edit this gradient at https://eltos.github.io/gradient/#Random%20gradient%206806=CF0065-676767-00CF00
    (0.000, (0.812, 0.000, 0.396)),
    (0.500, (0.404, 0.404, 0.404)),
    (1.000, (0.000, 0.812, 0.000))))

im2 = axs[5].scatter(X_embedded2[:,0], X_embedded2[:,1], c=silhouette_scores_pp2, s=10, linewidths = 0.2, edgecolors='white', cmap=cmap, vmin=-1, vmax=1)
axs[5].set_title("Colored on silhouette", fontsize = 15, style='italic')
axs[6].scatter(x_sorted, y_sorted, c=silhouette_scores_pp1[sorted_indices], s=10, linewidths = 0.2, edgecolors='white', cmap=cmap, vmin=-1, vmax=1)
axs[6].set_title("Colored on silhouette", fontsize = 15, style='italic')

cb = fig.colorbar(im, cax=axs[3], orientation='vertical')
axs[3].set_ylabel(f"precision/recall score", rotation = 270, labelpad=20, fontsize = 12) 
cb.outline.set_visible(False)

cb = fig.colorbar(im2, cax=axs[-1], orientation='vertical')
axs[-1].set_ylabel(f"silhouette coefficient", rotation = 270, labelpad=20, fontsize = 12) 
cb.outline.set_visible(False)

for i, ax in enumerate(axs):
    if i ==3 or i == 7:
        continue
    ax.set_axis_off()
    ax.set_aspect(1.0/ax.get_data_ratio(), adjustable='box')                      

fig.set_constrained_layout(True)
#plt.rcParams['figure.dpi'] = 1000
plt.savefig('generate_paper_results/results/finding_artifacts.png', dpi=1200)
