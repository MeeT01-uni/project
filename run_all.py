
import prepare_data
import pca_and_exploration
import train_models
import one_season_check


STEPS = [
    ("STEP 1 - Prepare the data", prepare_data),
    ("STEP 2 - PCA and data exploration", pca_and_exploration),
    ("STEP 3 - Train and evaluate KNN, Random Forest, SVM", train_models),
    ("STEP 4 - One-season check", one_season_check),
]

if __name__ == "__main__":
    for title, step in STEPS:
        print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
        step.main()
    print("\nDone. All results are in the 'results' folder.")
