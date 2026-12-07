
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)

import config
import helpers

CV = StratifiedKFold(n_splits=config.CV_FOLDS)


def load_dataset(n):
    data = pd.read_csv(config.DATA_DIR / f"df_ml_{n}.csv")
    return data, data[config.FEATURES], data[config.TARGET]


def train_and_test(model, x, y):

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    model.fit(x_train, y_train)
    train_accuracy = accuracy_score(y_train, model.predict(x_train))
    test_accuracy = accuracy_score(y_test, model.predict(x_test))
    return train_accuracy, test_accuracy


def evaluate(name, model, x, y, n):
    """Run every evaluation from the paper for one model on one dataset."""
    tag = f"{name} (df_ml_{n})"
    file_tag = f"{name.lower().replace(' ', '_')}_ml{n}"

    train_accuracy, test_accuracy = train_and_test(model, x, y)

    cv_accuracy = cross_val_score(model, x, y, cv=CV, scoring="accuracy").mean()

    cv_predictions = cross_val_predict(model, x, y, cv=CV)
    matrix = confusion_matrix(y, cv_predictions, labels=config.CLASS_VALUES)
    helpers.plot_confusion_matrix(matrix, f"{name} Confusion Matrix ML{n}",
                                  config.RESULTS_DIR / "confusion_matrices" / f"{file_tag}.png")

    class_accuracy = {cls: matrix[i, i] / matrix[i].sum()
                      for i, cls in enumerate(config.CLASS_NAMES)}

    curve = helpers.plot_learning_curve(
        model, x, y, CV, f"Learning Curve - {tag}",
        config.RESULTS_DIR / "learning_curves" / f"{file_tag}.png")

    probability_model = helpers.make_models(with_probabilities=True)[name]
    top_probabilities, is_correct = helpers.pred_proba_plot(
        probability_model, x, y, config.PROB_ITERATIONS, config.PROB_X_MIN,
        f"Prediction Probabilities - {tag}",
        config.RESULTS_DIR / "probability_histograms" / f"{file_tag}.png")
    in_band = (top_probabilities >= 0.4) & (top_probabilities <= 0.6)

    print(f"  {name:<14} train {train_accuracy:.1%} | test {test_accuracy:.1%} | "
          f"5-fold CV {cv_accuracy:.1%} | per class: loses {class_accuracy['team loses']:.1%}, "
          f"draw {class_accuracy['draw']:.1%}, wins {class_accuracy['team wins']:.1%}")

    return {
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "cv_accuracy": cv_accuracy,
        "cv_accuracy_pooled": accuracy_score(y, cv_predictions),
        "confusion_matrix": matrix.tolist(),
        "class_accuracy": class_accuracy,
        "draws_correct": int(matrix[1, 1]),
        "draws_total": int(matrix[1].sum()),
        "draws_predicted": int(matrix[:, 1].sum()),
        "learning_curve": curve,
        "share_probability_0.4_to_0.6": float(in_band.mean()),
        "mean_top_probability": float(top_probabilities.mean()),
        "histogram_accuracy": float(is_correct.mean()),
    }


def combined_random_forest(data_5, data_10):

    games = data_10["game_id"]
    x_5 = data_5.set_index("game_id").loc[games, config.FEATURES]
    x_10 = data_10.set_index("game_id").loc[games, config.FEATURES]
    y = data_10.set_index("game_id").loc[games, config.TARGET]

    def fit_and_predict(train, test):
        rf_5 = helpers.make_models()["Random Forest"].fit(x_5.iloc[train], y.iloc[train])
        rf_10 = helpers.make_models()["Random Forest"].fit(x_10.iloc[train], y.iloc[train])
        probabilities = (rf_5.predict_proba(x_5.iloc[test]) + rf_10.predict_proba(x_10.iloc[test])) / 2
        return rf_10.classes_[probabilities.argmax(axis=1)]

    train, test = train_test_split(np.arange(len(y)), test_size=config.TEST_SIZE,
                                   random_state=config.RANDOM_STATE)
    test_accuracy = accuracy_score(y.iloc[test], fit_and_predict(train, test))

    fold_accuracies = [accuracy_score(y.iloc[test], fit_and_predict(train, test))
                       for train, test in CV.split(x_10, y)]

    print(f"  Combined RF (ML5 + ML10 probabilities): test {test_accuracy:.1%} | "
          f"5-fold CV {np.mean(fold_accuracies):.1%}")
    return {"test_accuracy": test_accuracy, "cv_accuracy": float(np.mean(fold_accuracies))}


def main():
    for folder in ["confusion_matrices", "learning_curves", "probability_histograms"]:
        (config.RESULTS_DIR / folder).mkdir(parents=True, exist_ok=True)

    results, rows = {}, []
    datasets = {}
    for n in config.LAST_N_MATCHES:
        data, x, y = load_dataset(n)
        datasets[n] = data
        majority = y.value_counts(normalize=True).max()
        print(f"\ndf_ml_{n}: {len(data)} matches | baseline (always 'team wins') = {majority:.1%}")

        results[f"ml{n}"] = {"n_matches": len(data), "majority_baseline": majority, "models": {}}
        for name, model in helpers.make_models().items():
            metrics = evaluate(name, model, x, y, n)
            results[f"ml{n}"]["models"][name] = metrics
            rows.append({
                "dataset": f"df_ml_{n}", "model": name,
                "train_acc": metrics["train_accuracy"], "test_acc": metrics["test_accuracy"],
                "cv_acc": metrics["cv_accuracy"],
                "acc_team_loses": metrics["class_accuracy"]["team loses"],
                "acc_draw": metrics["class_accuracy"]["draw"],
                "acc_team_wins": metrics["class_accuracy"]["team wins"],
                "draws_correct": f'{metrics["draws_correct"]}/{metrics["draws_total"]}',
            })

    print()
    results["combined_rf"] = combined_random_forest(datasets[5], datasets[10])

    with open(config.RESULTS_DIR / "metrics.json", "w") as file:
        json.dump(results, file, indent=2, default=float)
    summary = pd.DataFrame(rows)
    summary.round(4).to_csv(config.RESULTS_DIR / "metrics_summary.csv", index=False)
    print(f"\nSaved metrics.json, metrics_summary.csv and figures in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
