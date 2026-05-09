import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import pandas as pd
import seaborn as sns

def pca_scatterplots(X, models_dict, random_state=42, s=18, alpha=0.75):

    Z = PCA(n_components=2, random_state=random_state).fit_transform(X)
    fig, axes = plt.subplots(1, len(models_dict), figsize=(16, 5), sharex=True, sharey=True)

    for ax, (title, labels) in zip(axes, models_dict.items()):
        counts = pd.Series(labels).value_counts().sort_index()

        sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, s=s, alpha=alpha, cmap="tab10")

        n_text = ", ".join([f"{k}:{v}" for k, v in counts.items()])
        ax.set_title(f"{title}\n(n={n_text})")
        ax.set_xlabel("PC1")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("PC2")
    plt.tight_layout()
    plt.show()

def boxplots_grid(df, num_cols, labels, title="Distribuciones por cluster", cols=3, figsize=(14, 8)):
    tmp = df.copy()
    tmp["cluster"] = labels

    n = len(num_cols)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        sns.boxplot(data=tmp, x="cluster", y=col, ax=axes[i], color="steelblue")
        axes[i].set_title(col)
        axes[i].grid(True, alpha=0.2)

    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    plt.show()

def crosstabs(df, labels, colname):
    tmp = df.copy()
    tmp["cluster"] = labels
    tab = pd.crosstab(tmp["cluster"], tmp[colname], normalize="index")
    display(tab)
    tab.plot(kind="bar", stacked=True, figsize=(6,4), title=f"Proporción de {colname} dentro de clusters")
    plt.ylabel("Proporción")
    plt.show()

