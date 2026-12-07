
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config

CLASS_COLOURS = {-1: "tab:red", 0: "tab:gray", 1: "tab:green"}


def make_models(with_probabilities=False):

    knn = KNeighborsClassifier(n_neighbors=config.KNN_NEIGHBOURS)

    random_forest = RandomForestClassifier(
        n_estimators=config.RF_N_TREES,
        max_depth=config.RF_MAX_DEPTH,
        max_features=config.RF_MAX_FEATURES,
        random_state=config.RANDOM_STATE,
    )

    svm = SVC(
        kernel=config.SVM_KERNEL,
        C=config.SVM_C,
        gamma=config.SVM_GAMMA,
        random_state=config.RANDOM_STATE,
    )
    if with_probabilities:
        svm = CalibratedClassifierCV(svm, ensemble=False)

    return {
        "KNN": make_pipeline(StandardScaler(), knn),
        "Random Forest": make_pipeline(StandardScaler(), random_forest),
        "SVM": make_pipeline(StandardScaler(), svm),
    }


def scree_plot(pca, title, save_path):
   
    percent = pca.explained_variance_ratio_ * 100
    numbers = np.arange(1, len(percent) + 1)

    plt.figure(figsize=(9, 5))
    plt.bar(numbers, percent, color="steelblue", label="Each component")
    plt.plot(numbers, np.cumsum(percent), "o-", color="darkorange", label="Cumulative")
    for number, value in zip(numbers, percent):
        plt.text(number, value + 1, f"{value:.1f}%", ha="center", fontsize=8)
    plt.xticks(numbers)
    plt.xlabel("Principal component")
    plt.ylabel("Variance explained (%)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def pc1_pc2_xplot(pcs, y, title, save_path):
    """Scatter plot of PC1 vs PC2, each point coloured by the match result."""
    plt.figure(figsize=(8, 6))
    for value, name in zip(config.CLASS_VALUES, config.CLASS_NAMES):
        mask = (y == value).to_numpy()
        plt.scatter(pcs[mask, 0], pcs[mask, 1], s=10, alpha=0.5,
                    color=CLASS_COLOURS[value], label=name)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.legend(title=config.TARGET)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def draw_cross_plot(data, title, save_path):
  
    draws = data[data[config.TARGET] == 0]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, team_col, opp_col in zip(axes.ravel(), config.TEAM_FEATURES, config.OPPONENT_FEATURES):
        ax.scatter(draws[team_col], draws[opp_col], s=10, alpha=0.6, color="blue", label="draw")
        low = min(draws[team_col].min(), draws[opp_col].min())
        high = max(draws[team_col].max(), draws[opp_col].max())
        ax.plot([low, high], [low, high], "r--", linewidth=1)
        ax.set_xlabel(team_col)
        ax.set_ylabel(opp_col)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(matrix, title, save_path):

    display = ConfusionMatrixDisplay(matrix, display_labels=config.CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(6, 5))
    display.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_learning_curve(model, x, y, cv, title, save_path):
  
    sizes, train_scores, cv_scores = learning_curve(
        model, x, y, cv=cv, train_sizes=np.linspace(0.1, 1.0, 10), scoring="accuracy"
    )
    train_mean, cv_mean = train_scores.mean(axis=1), cv_scores.mean(axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(sizes, train_mean, "o-", color="tab:red", label="Training accuracy")
    plt.fill_between(sizes, train_mean - train_scores.std(axis=1),
                     train_mean + train_scores.std(axis=1), color="tab:red", alpha=0.15)
    plt.plot(sizes, cv_mean, "o-", color="tab:green", label="Cross-validation accuracy")
    plt.fill_between(sizes, cv_mean - cv_scores.std(axis=1),
                     cv_mean + cv_scores.std(axis=1), color="tab:green", alpha=0.15)
    plt.xlabel("Number of training matches")
    plt.ylabel("Accuracy")
    plt.ylim(0.2, 1.05)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    return {"sizes": sizes.tolist(), "train": train_mean.tolist(), "cv": cv_mean.tolist()}


def pred_proba_plot(model, x, y, iterations, x_min, title, save_path):

    top_probabilities, is_correct = [], []
    for i in range(iterations):
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=config.TEST_SIZE, random_state=i
        )
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)
        predicted = model.classes_[probabilities.argmax(axis=1)]
        top_probabilities.extend(probabilities.max(axis=1))
        is_correct.extend(predicted == y_test.to_numpy())

    top_probabilities = np.array(top_probabilities)
    is_correct = np.array(is_correct)

    bins = np.arange(x_min, 1.0001, 0.05)
    plt.figure(figsize=(8, 5))
    plt.hist([top_probabilities[is_correct], top_probabilities[~is_correct]], bins=bins,
             color=["green", "pink"], label=["Correct", "Incorrect"], edgecolor="black")
    plt.xlabel("Prediction probability")
    plt.ylabel(f"Number of predictions ({iterations} runs)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    return top_probabilities, is_correct
