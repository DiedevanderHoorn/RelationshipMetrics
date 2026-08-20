# RelationshipMetrics
## Why Can't I See My Clusters?
This repository contains code for two DR quality metrics inspired by the well-known concepts of *precision* and *recall*, aiming to provide insight into the reasons for DR layouts failing to display expected cluster structures. For more details, please refer to https://arxiv.org/abs/2509.04222.

### Interpretation
The table below details how these values could be interpreted. Please be mindful that if the values for recall and precision are good but the projection does not look as expected, it is a good idea to tune the hyperparameters that impact the mapping.

| Recall \ Precision | Low       | High      |
|--------------|-----------|-----------|
| **Low**      | Local neighborhoods do not reflect class labels, and labels are not contained within coherent groups.  | Local neighborhoods reflect class labels, but not in a single coherent group for each label. |
| **High**     | Local neighborhoods do not reflect class labels, but for each label, most elements are contained within a coherent group. | Local neighborhoods reflect class labels, and for each label most elements are contained within a coherent group. |

### Estimating `n_neighbors` (UMAP) or `perplexity` (t-SNE)
Through these metrics, it is also possible to provide an estimate for a good value to use as the parameter that sets the neighborhood size. We implemented this by optimizing the f-score through Bayesian Optimization. The `run_example` file also contains information on how to do this.

## Example Usage
To get scores given a similarity matrix:
```python
from RelationshipMetrics import RelationshipMetrics

rm = RelationshipMetric(similarity_matrix, y)
prec_pp = rm.get_precision()
rec_pp = rm.get_recall(alpha=alpha)
f_score_global = rm.f_score_weight(prec_pp, rec_pp, y, beta=beta, option='global')

```
The similarity matrix should be a CSR representation of the output graph. The `utils.py` file contains code on how to get these graphs for UMAP and t-SNE (in the function `generate_similarity_matrix`) using the [UMAP implementation by Leland McInnes et al.](https://umap-learn.readthedocs.io/en/latest/) and the [t-SNE implementation from scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html).

The `run_example.py` file contains a function (`f_score_optimization_bayesian`). to find an estimate for the neighborhood parameter, based on Bayesian Optimization.

To get a full example:
1. Clone this repository
2. Run `pip install -r requirements.txt`
3. Run `python run_example.py`

The `run_example.py` script has the following command line options:
| Argument                    | Type    | Default     | Description                                                                 |
|-----------------------------|---------|-------------|-----------------------------------------------------------------------------|
| `-d`, `--dataset`           | string  | `iris`      | Dataset to use: `iris`, `wine`, `digits`, `breastcancer`, or custom (should be the name of the folder that contains `X.npy` and `y.npy`).       |
| `-n`, `--neighborhood_size`| int     | `15`        | Neighborhood size (`perplexity` for t-SNE, `n_neighbors` for UMAP).        |
| `-t`, `--technique`         | string  | `t-SNE`     | Dimensionality reduction technique: `t-SNE` or `UMAP`.                      |
| `-s`, `--show`              | flag    | `False`     | If set, show a plot of the projected embedding.                            |
| `-a`, `--alpha`             | float   | `0.25`      | Alpha for recall score (higher = denser clusters expected).                |
| `-b`, `--beta`              | float   | `0.25`      | Beta for F-score (lower = more emphasis on precision).                     |
| `-e`, `--estimate`          | flag    | `False`     | If set, estimate the optimal neighborhood size instead of using `-n`.      |
| `-c`, `--class_`            | int     | `None`      | Class index to optimize for (only used when `--estimate` is set).          |

### Adding your own data
You can add your own data by adding this to the data folder with an `X.npy` and `y.npy` file containing the high-dimensional data and any labels respectively. 

## Recreating Paper Results
### Environment
The experiments were tested on Windows 11, Python version 3.11.

### Setup
The folder *generate_paper_results* contains 4 scripts that correspond to each of figures in the usage scenarios in the paper (e.g. *fig7.py* corresponds to figure 7). Additionally, there are 3 scripts that generate the quantitative results found in the supplemental material (runtime.py, robustness.py and correlations.py). To generate any of the results, take the following steps:
1. Clone this repository
3. Run `pip install -r requirements-results.txt`
4. Run `python -m generate_paper_results.<script name>`
For instance, to reproduce the results of usage scenario C, run `python -m generate_paper_results.fig7`. The figure will then appear in *generate_paper_results/results*. All commands should be executed from the repository root directory. 

For any of the quantitative results (as in the supplemental materials), we use the datasets used in the survey paper Toward a Quantitative Survey of Dimension Reduction Techniques by Espadoto et al., 2019, the datasets can be found [here](https://mespadoto.github.io/proj-quant-eval/post/datasets/).

Note: The figures produced by the scripts correspond to the underlying visualizations used in the paper. Most figures in the manuscript contain additional annotations and formatting adjustments that were added manually using Adobe Illustrator for publication purposes and are therefore not reproduced automatically by the provided scripts.
