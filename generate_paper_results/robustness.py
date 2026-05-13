from utils import load_data
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import random
from RelationshipMetrics import RelationshipMetric
from utils import generate_similarity_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def shuffle_x_percent(labels, percent):
    indices = random.sample(range(len(labels)), int(len(labels) * percent))
    shuffled = random.sample([labels[i] for i in indices], len(indices))
    for i, idx in zip(shuffled, indices):
        labels[idx] = i
    return labels

def run_experiment():
    datasets = ['breastcancer', 'digits', 'iris', 'wine'] #DOWNLOAD RELEVANT FILES FROM:  https://mespadoto.github.io/proj-quant-eval/post/datasets/
    results = []
    techniques = ['UMAP', 't-SNE']
    for technique in techniques:
        for dataset in datasets:
            X, y = load_data('data', dataset)
            X = MinMaxScaler().fit_transform(X)
            y = LabelEncoder().fit_transform(y)

            mixedness_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            for mixedness in mixedness_levels:
                shuffled_y = shuffle_x_percent(y, mixedness)
                sim = generate_similarity_matrix(X, 15, technique)
                rm = RelationshipMetric(sim, shuffled_y)
                prec_pp = rm.get_precision()
                rec_pp = rm.get_recall(alpha=0.25)
                f_score = rm.f_score_weight(prec_pp, rec_pp, shuffled_y, beta=0.25, option='global')
                print(f"{dataset}, {mixedness}, {f_score}")
                results.append({
                    "technique" : technique,
                    "dataset" : dataset,
                    "mixedness" : mixedness,
                    "f25-score" : f_score
                })
    pd.DataFrame(results).to_csv("generate_paper_results/results/robustness_results.csv", index=False) 

def create_plot():
    df = pd.read_csv("generate_paper_results/results/robustness_results.csv")   

    plt.figure()
    
    df["mixedness_percent"] = df["mixedness"] * 100

    # Use seaborn lineplot with hue and style
    ax = sns.lineplot(
        data=df,
        x="mixedness_percent",
        y="f25-score",
        hue="dataset",
        style="technique",
        markers=True,
        dashes=True,
        palette="colorblind",
        alpha=0.8
    )

    sns.despine(top=True, right=True)

    legend = ax.get_legend()

    # Set all legend text colors to black (or default)
    for text in legend.get_texts():
        text.set_color("black")

    # Set just the group headers ("dataset" and "technique") to white
    legend_group_titles = ["dataset", "technique"]
    for text in legend.get_texts():
        if text.get_text() in legend_group_titles:
            text.set_color("white")

    legend.set_frame_on(False)

    plt.xlabel("Label shuffle (%)")
    plt.ylabel(r"$f_{0.25}-score$")
    #plt.legend(title="Dataset / Technique")
    plt.tight_layout()
    plt.savefig("generate_paper_results/results/robustness_linechart.png", dpi=300)
   

if __name__ == "__main__":
    run_experiment()
    create_plot()