import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd

def correlation_per_dataset_all(metric):
    fig, axs = plt.subplots(1, 2, figsize=(14,14), sharey= True, sharex=True, squeeze=False)
    
    df = pd.read_csv('generate_paper_results/results_full.csv')
    relevant = ['dataset', 'technique', 'dsc', 'silhouette', 'steadiness', 'cohesiveness', 'scale_norm_stress', 'trustworthiness', 'continuity', 'neighb_hit', 'shepard_goodness', 'l_trustworthiness', 'l_continuity']

    corr_matrices_rows = []
    corr_matrices_rows_umap = []
    datasets = []
   
    labels = df.columns.values.tolist()
    to_remove = list(filter(lambda l: l not in relevant, labels))

    target_var = metric
    to_remove.remove(target_var)

    for (dataset, technique), group in df.groupby(['dataset', 'technique']):
        numeric_vars = group.select_dtypes(include=['number'])
        target_corr = numeric_vars.drop(columns=to_remove)
        labels = target_corr.columns.values.tolist()
        corr_matrix = target_corr.corr()
        if technique == 't-SNE':
            datasets.append(dataset)
            corr_matrices_rows.append(corr_matrix[target_var])
        if technique == 'UMAP':
            corr_matrices_rows_umap.append(corr_matrix[target_var])

    res = np.vstack(corr_matrices_rows)
    res = res[:, :-1]
    res_umap = np.vstack(corr_matrices_rows_umap)
    res_umap = res_umap[:, :-1]
    labels.remove(target_var)

    sns.heatmap(res, annot=True, ax = axs[0,0], cmap='coolwarm', fmt='.2f', linewidths=0.5, vmin=-1, vmax=1, cbar=False, annot_kws={'size': 14})
    sns.heatmap(res_umap, annot=True, ax = axs[0,1], cmap='coolwarm', fmt='.2f', linewidths=0.5, vmin=-1, vmax=1, cbar=False, annot_kws={'size': 14})

    metrics = [r"$f_{0.25}-score$", "Precision", r"Recall ($\alpha = 0.25$)"]
    print(datasets)
    print(res.shape)
    print(labels)
    
    j = 0
    for i, ax in enumerate(axs.flatten()):
        locs = ax.get_xticks()
        ylocs = ax.get_yticks()
        if i % 2 == 0:
            ax.set_yticks(rotation=0,  ticks=ylocs, labels=datasets, fontsize = 16)
        else:
            ax.yaxis.set_label_coords(1.05, 0.5)
            ax.set_ylabel(f'{metrics[j]}', labelpad = 150, fontsize = 18)
            j += 1
        ax.set_xticks(rotation=45, ticks = locs, ha="right", labels=labels, fontsize = 16)
            
    #plt.rcParams['figure.dpi'] = 300
    axs[0,0].set_title(f"t-SNE", fontsize = 15)
    axs[0,1].set_title(f"UMAP", fontsize = 15)
    plt.tight_layout()
    plt.savefig(f'generate_paper_results/results/correlations_{metric}_full.png', dpi = 300)

def correlation_per_dataset_compact():
    fig, axs = plt.subplots(3, 2, figsize=(13,14), sharey= True, sharex=True)

    for i, metric in enumerate(['f025_score', 'precision', 'recall']):
        df = pd.read_csv('generate_paper_results/results_wellsep.csv')
        corr_matrices_rows = []
        corr_matrices_rows_umap = []
        datasets = []
        relevant = ['dataset', 'technique', 'dsc', 'silhouette', 'steadiness', 'cohesiveness', 'neighb_hit', 'l_trustworthiness', 'l_continuity']
        labels = df.columns.values.tolist()
        to_remove = list(filter(lambda l: l not in relevant, labels))

        target_var = metric
        to_remove.remove(target_var)

        for (dataset, technique), group in df.groupby(['dataset', 'technique']):
            numeric_vars = group.select_dtypes(include=['number'])
            target_corr = numeric_vars.drop(columns=to_remove)
            labels = target_corr.columns.values.tolist()
            corr_matrix = target_corr.corr()
            if technique == 't-SNE':
                datasets.append(dataset)
                corr_matrices_rows.append(corr_matrix[target_var])
            if technique == 'UMAP':
                corr_matrices_rows_umap.append(corr_matrix[target_var])


        
        res = np.vstack(corr_matrices_rows)
        res = res[:, :-1]
        res_umap = np.vstack(corr_matrices_rows_umap)
        res_umap = res_umap[:, :-1]
        labels.remove(target_var)

        res = np.where(np.isfinite(res), res, np.nan)
        res_umap = np.where(np.isfinite(res_umap), res_umap, np.nan)

        sns.heatmap(res, annot=True, ax = axs[i,0], cmap='coolwarm', fmt='.2f', linewidths=0.5, vmin=-1, vmax=1, cbar=False, annot_kws={'size': 14})
        sns.heatmap(res_umap, annot=True, ax = axs[i,1], cmap='coolwarm', fmt='.2f', linewidths=0.5, vmin=-1, vmax=1, cbar=False, annot_kws={'size': 14})

        metrics = [r"$f_{0.25}-score$", "Precision", r"Recall ($\alpha = 0.25$)"]
        
        j = 0
        for i, ax in enumerate(axs.flatten()):
            locs = ax.get_xticks()
            ylocs = ax.get_yticks()
            if i % 2 == 0:
                ax.set_yticks(rotation=0,  ticks=ylocs, labels=datasets, fontsize = 16)
            else:
                ax.yaxis.set_label_coords(1.05, 0.5)
                ax.set_ylabel(f'{metrics[j]}', labelpad = 150, fontsize = 18)
                j += 1
            ax.set_xticks(rotation=45, ticks = locs, ha="right", labels=labels, fontsize = 16)
            
    plt.rcParams['figure.dpi'] = 300
    axs[0,0].set_title(f"t-SNE", fontsize = 15)
    axs[0,1].set_title(f"UMAP", fontsize = 15)
    plt.tight_layout()
    plt.savefig(f'generate_paper_results/results/correlations_compact.png', dpi = 300)

correlation_per_dataset_all('f025_score')
correlation_per_dataset_all('recall')
correlation_per_dataset_all('precision')
correlation_per_dataset_compact()