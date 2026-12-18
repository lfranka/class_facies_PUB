"""Build 04_exploratoria.ipynb: exploratory and unsupervised analysis of the attributes.

Run from the project root:
    python scripts/build_04_exploratoria.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("04_exploratoria.ipynb")

cells = []

cells.append(markdown_cell("""
    # 04 - Exploratory and unsupervised analysis of the pixel attributes

    Course item 1: descriptive statistics per facies, correlations, PCA and K-means, on a
    random sample of pixels from the training block. K-means only sees seismic attributes
    (not depth); its agreement with the facies is measured with ARI and NMI.
    Needs `01_dados.ipynb` and `03_atributos.ipynb`.
"""))

cells.append(markdown_cell("""
    ## Imports
"""))
cells.append(code_cell("""
    import random
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    from utils.attributes import attribute_paths, load_attribute_volumes
    from utils.data import INLINE, get_section
    from utils.io import load_json, make_run_dir, save_json
    from utils.plot import (FACIES_NAMES, apply_style, plot_attribute_boxplots, plot_cluster_section,
                            plot_correlation_matrix, plot_kmeans_selection, plot_pca_summary,
                            save_figure, section_extent)
    from utils.tabular import (feature_names, gather_features, sample_pixel_positions,
                               section_features, sort_positions)

    apply_style()
"""))

cells.append(markdown_cell("""
    ## Constants and paths
"""))
cells.append(code_cell("""
    RAW_VOLUME_DIR = Path("data/raw/f3_benchmark/data")
    TRAIN_SEISMIC_PATH = RAW_VOLUME_DIR / "train" / "train_seismic.npy"
    TRAIN_LABELS_PATH = RAW_VOLUME_DIR / "train" / "train_labels.npy"
    SPLIT_PATH = Path("data/processed/split.json")
    ATTRIBUTE_DIR = Path("data/processed/attributes")
    RESULTS_BASE_DIR = Path("results/04_exploratory")

    N_SAMPLE_PIXELS = 200_000  # random pixels of the training block
    N_SCATTER_POINTS = 20_000  # points drawn in the PCA scatter
    K_VALUES = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    N_FACIES = 6  # K used for the cluster map, to compare with the six facies
    KMEANS_N_INIT = 10
    SILHOUETTE_SAMPLE = 5_000  # silhouette is quadratic in the number of points

    FIRST_INLINE = 300
    FIRST_CROSSLINE = 300
    EXAMPLE_INLINE = 500  # inside the training block
    AMPLITUDE_CLIP_PERCENTILE = 99

    SEED = 0
"""))

cells.append(markdown_cell("""
    ## Seeds
"""))
cells.append(code_cell("""
    random.seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
"""))

cells.append(markdown_cell("""
    ## Output folder
"""))
cells.append(code_cell("""
    run_dir = make_run_dir(RESULTS_BASE_DIR, "exploratory")
    figures_dir = run_dir / "figures"
    print("Outputs of this run:", run_dir)
"""))

cells.append(markdown_cell("""
    ## Data
    Opens the amplitudes, labels and attributes of the training volume as memory maps.
"""))
cells.append(code_cell("""
    split = load_json(SPLIT_PATH)["index_ranges_half_open"]
    seismic = np.load(TRAIN_SEISMIC_PATH, mmap_mode="r")  # (inline, crossline, depth)
    labels = np.load(TRAIN_LABELS_PATH, mmap_mode="r")
    attribute_volumes = load_attribute_volumes(attribute_paths(ATTRIBUTE_DIR, "train"))
    print("Training block (inline indices):", split["train"])
"""))

cells.append(markdown_cell("""
    ## Pixel sample
    Uniform random pixels of the training block (class proportions are kept). The depth
    sample is stored as an extra column for the correlation analysis only.
"""))
cells.append(code_cell("""
    positions = sort_positions(sample_pixel_positions(seismic.shape, split["train"], N_SAMPLE_PIXELS, rng))
    names = feature_names(include_depth=True)
    features = gather_features(seismic, attribute_volumes, positions, include_depth=True)  # (pixel, feature)
    pixel_labels = np.asarray(labels[positions])
    attribute_names = names[:-1]  # without depth
    attribute_features = features[:, :-1]
    print("Feature matrix:", features.shape)
    print("Features:", names)
"""))

cells.append(markdown_cell("""
    ## Descriptive statistics per facies
    Mean and standard deviation of each feature for each facies.
"""))
cells.append(code_cell("""
    table = pd.DataFrame(features, columns=names)
    table["facies"] = pd.Categorical.from_codes(pixel_labels, categories=FACIES_NAMES)
    statistics = table.groupby("facies", observed=False).agg(["mean", "std"])
    statistics.to_csv(run_dir / "feature_statistics_per_facies.csv")
    statistics.round(3).T
"""))

cells.append(markdown_cell("""
    ## Figure: attribute distributions per facies
"""))
cells.append(code_cell("""
    fig = plot_attribute_boxplots(attribute_features, pixel_labels, attribute_names)
    save_figure(fig, figures_dir / "attribute_boxplots.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Correlations
    Pearson correlation between all features, including depth: attributes strongly
    correlated with depth carry the depth cue tested in H1.
"""))
cells.append(code_cell("""
    correlation = np.corrcoef(features, rowvar=False)
    correlation_table = pd.DataFrame(correlation, index=names, columns=names)
    correlation_table.to_csv(run_dir / "feature_correlation.csv")
    fig = plot_correlation_matrix(correlation, names)
    save_figure(fig, figures_dir / "feature_correlation.pdf")
    plt.show()
    correlation_table.round(2)
"""))

cells.append(markdown_cell("""
    ## PCA
    On standardized seismic attributes (without depth): explained variance and the
    first two components coloured by facies.
"""))
cells.append(code_cell("""
    scaler = StandardScaler()
    standardized = scaler.fit_transform(attribute_features)
    pca = PCA(random_state=SEED)
    scores = pca.fit_transform(standardized)

    loadings = pd.DataFrame(pca.components_.T, index=attribute_names,
                            columns=[f"PC{i + 1}" for i in range(len(attribute_names))])
    loadings.to_csv(run_dir / "pca_loadings.csv")
    scatter_indices = rng.choice(len(scores), size=N_SCATTER_POINTS, replace=False)
    fig = plot_pca_summary(pca.explained_variance_ratio_, scores[scatter_indices, :2],
                           pixel_labels[scatter_indices])
    save_figure(fig, figures_dir / "pca_summary.pdf")
    plt.show()
    print("Explained variance (%):", np.round(100 * pca.explained_variance_ratio_, 1))
    loadings.iloc[:, :3].round(2)
"""))

cells.append(markdown_cell("""
    ## K-means for several K
    Inertia and silhouette describe the clustering itself; ARI and NMI measure how well the
    clusters match the facies (1 = perfect, 0 = chance).
"""))
cells.append(code_cell("""
    silhouette_indices = rng.choice(len(standardized), size=SILHOUETTE_SAMPLE, replace=False)
    kmeans_rows = []
    kmeans_models = {}
    for n_clusters in K_VALUES:
        model = KMeans(n_clusters=n_clusters, n_init=KMEANS_N_INIT, random_state=SEED)
        clusters = model.fit_predict(standardized)
        kmeans_models[n_clusters] = model
        kmeans_rows.append({
            "K": n_clusters,
            "inertia": float(model.inertia_),
            "silhouette": float(silhouette_score(standardized[silhouette_indices],
                                                 clusters[silhouette_indices])),
            "ARI": float(adjusted_rand_score(pixel_labels, clusters)),
            "NMI": float(normalized_mutual_info_score(pixel_labels, clusters)),
        })
    kmeans_table = pd.DataFrame(kmeans_rows).set_index("K")
    kmeans_table.to_csv(run_dir / "kmeans_selection.csv")
    best_k = int(kmeans_table["silhouette"].idxmax())
    print(f"K with the highest silhouette: {best_k}")
    kmeans_table.round(3)
"""))

cells.append(markdown_cell("""
    ## Figure: choosing K
"""))
cells.append(code_cell("""
    fig = plot_kmeans_selection(K_VALUES, list(kmeans_table["inertia"]), list(kmeans_table["silhouette"]),
                                list(kmeans_table["ARI"]), list(kmeans_table["NMI"]))
    save_figure(fig, figures_dir / "kmeans_selection.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Clusters against facies (K = 6)
    Fraction of each facies assigned to each cluster (rows sum to 1).
"""))
cells.append(code_cell("""
    clusters_k6 = kmeans_models[N_FACIES].predict(standardized)
    contingency = pd.crosstab(pd.Categorical.from_codes(pixel_labels, categories=FACIES_NAMES),
                              clusters_k6, normalize="index")
    contingency.index.name = "facies"
    contingency.columns.name = "cluster"
    contingency.to_csv(run_dir / "contingency_facies_clusters_k6.csv")
    contingency.round(2)
"""))

cells.append(markdown_cell("""
    ## Figure: clusters on a training inline
    Every pixel of the section is standardized with the same scaler and assigned to a
    K = 6 cluster.
"""))
cells.append(code_cell("""
    inline_index = EXAMPLE_INLINE - FIRST_INLINE
    section_matrix = section_features(seismic, attribute_volumes, INLINE, inline_index, include_depth=False)
    seismic_section = get_section(seismic, INLINE, inline_index)  # (depth, crossline)
    cluster_section = kmeans_models[N_FACIES].predict(scaler.transform(section_matrix)).reshape(seismic_section.shape)
    label_section = get_section(labels, INLINE, inline_index)
    extent = section_extent(FIRST_CROSSLINE, seismic_section.shape[1], seismic_section.shape[0])
    clip = float(np.percentile(np.abs(seismic_section), AMPLITUDE_CLIP_PERCENTILE))
    fig = plot_cluster_section(seismic_section, label_section, cluster_section, extent, clip, "Crossline")
    save_figure(fig, figures_dir / f"kmeans_inline_{EXAMPLE_INLINE}.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
"""))
cells.append(code_cell("""
    summary = {
        "n_sample_pixels": N_SAMPLE_PIXELS,
        "features": names,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "kmeans": kmeans_rows,
        "best_k_silhouette": best_k,
        "correlation_with_depth": correlation_table["depth"].drop("depth").to_dict(),
    }
    save_json(summary, run_dir / "exploratory_summary.json")
    print(f"PC1 + PC2 explain {100 * pca.explained_variance_ratio_[:2].sum():.1f}% of the variance")
    print(f"K = {N_FACIES}: ARI {kmeans_table.loc[N_FACIES, 'ARI']:.3f}, NMI {kmeans_table.loc[N_FACIES, 'NMI']:.3f}")
"""))

write_notebook(cells, NOTEBOOK_PATH)
