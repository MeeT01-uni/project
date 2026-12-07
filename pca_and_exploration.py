
import json

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import config
import helpers


def run_pca(n, out_dir):
    
    data = pd.read_csv(config.DATA_DIR / f"df_ml_{n}.csv")
    x = StandardScaler().fit_transform(data[config.FEATURES])
    y = data[config.TARGET]

    pca = PCA()
    pcs = pca.fit_transform(x)

    helpers.scree_plot(pca, f"PCA Scree Plot (df_ml_{n})", out_dir / f"scree_plot_ml{n}.png")
    helpers.pc1_pc2_xplot(pcs, y, f"PCA X-Plot (df_ml_{n})", out_dir / f"pc1_pc2_xplot_ml{n}.png")

    percent = (pca.explained_variance_ratio_ * 100).round(2).tolist()
    print(f"df_ml_{n}: PC1 = {percent[0]:.1f}%, PC2 = {percent[1]:.1f}%, "
          f"PC1 + PC2 = {percent[0] + percent[1]:.1f}%")
    return {"variance_percent": percent}


def main():
    out_dir = config.RESULTS_DIR / "pca_and_exploration"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("PCA (paper reports PC1 = 37.9%, PC2 = 30.8% on df_ml_10)")
    results = {f"ml{n}": run_pca(n, out_dir) for n in config.LAST_N_MATCHES}

    data_10 = pd.read_csv(config.DATA_DIR / "df_ml_10.csv")
    helpers.draw_cross_plot(data_10, "Data Averaged Over 10 Games - Draws Only",
                            out_dir / "cross_plot_draws_ml10.png")
    print(f"Saved draw-only cross plot ({(data_10[config.TARGET] == 0).sum()} draws)")

    with open(out_dir / "pca_results.json", "w") as file:
        json.dump(results, file, indent=2)
    print(f"Figures saved in {out_dir}")


if __name__ == "__main__":
    main()
