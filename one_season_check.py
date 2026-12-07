
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_predict

import config
import helpers
from train_models import CV, train_and_test


def main():
    rows = []
    for n in config.LAST_N_MATCHES:
        data = pd.read_csv(config.DATA_DIR / f"df_ml_{n}.csv")
        for season, part in data.groupby("season"):
            x, y = part[config.FEATURES], part[config.TARGET]
            for name, model in helpers.make_models().items():
                train_accuracy, test_accuracy = train_and_test(model, x, y)
                predictions = cross_val_predict(model, x, y, cv=CV)
                matrix = confusion_matrix(y, predictions, labels=config.CLASS_VALUES)
                rows.append({
                    "dataset": f"df_ml_{n}", "model": name, "season": season,
                    "matches": len(part),
                    "train_acc": train_accuracy,
                    "test_acc": test_accuracy,
                    "cv_acc": accuracy_score(y, predictions),
                    "draw_acc": matrix[1, 1] / matrix[1].sum(),
                })

    table = pd.DataFrame(rows)
    table.round(4).to_csv(config.RESULTS_DIR / "one_season_check.csv", index=False)

    average = (table.groupby(["dataset", "model"])[["matches", "train_acc", "test_acc", "cv_acc", "draw_acc"]]
               .mean().round(3))
    print("Average over the 6 seasons (each season trained and tested on its own):\n")
    print(average.to_string())
    print(f"\nSaved {config.RESULTS_DIR / 'one_season_check.csv'}")


if __name__ == "__main__":
    main()
