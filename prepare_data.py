import numpy as np
import pandas as pd

import config


def load_matches():
  
    matches = pd.read_csv(config.DATASET_FILE)
    matches["date"] = pd.to_datetime(matches["date"])
    return matches.sort_values(["date", "game_id"]).reset_index(drop=True)


def one_row_per_team(matches):
  
    parts = []
    for side, other in [("home", "away"), ("away", "home")]:
        part = pd.DataFrame({
            "game_id": matches["game_id"],
            "season": matches["season"],
            "date": matches["date"],
            "team": matches[f"{side}_team"],
            "side": side,
        })
        for stat in config.STATS:
            part[f"{stat}_diff"] = matches[f"{side}_{stat}"] - matches[f"{other}_{stat}"]
        parts.append(part)
    return pd.concat(parts).sort_values(["date", "game_id"]).reset_index(drop=True)


def last_n_average(team_rows, n):
 
    diff_columns = [f"{stat}_diff" for stat in config.STATS]
    per_team = team_rows.groupby(["season", "team"])[diff_columns]
    return per_team.transform(lambda column: column.shift(1).rolling(n, min_periods=n).mean())


def build_dataset(matches, team_rows, n):
    
    averages = last_n_average(team_rows, n)
    averages["game_id"] = team_rows["game_id"]
    averages["side"] = team_rows["side"]
    home = averages[averages["side"] == "home"].set_index("game_id")
    away = averages[averages["side"] == "away"].set_index("game_id")

    data = matches[["game_id", "season", "date", "home_team", "away_team",
                    "home_goals", "away_goals"]].set_index("game_id")

    for stat, name in config.STATS.items():
        data[f"Team Av {name} Diff"] = home[f"{stat}_diff"]
    for stat, name in config.STATS.items():
        data[f"Opponent Av {name} Diff"] = away[f"{stat}_diff"]

    data[config.TARGET] = np.sign(data["home_goals"] - data["away_goals"]).astype(int)

    return data.dropna().reset_index()


def season_name(code):
    
    text = str(code)
    return f"20{text[:2]}/{text[2:]}"


def main():
    config.DATA_DIR.mkdir(exist_ok=True)

    matches = load_matches()
    seasons = ", ".join(season_name(s) for s in sorted(matches["season"].unique()))
    print(f"Loaded {len(matches)} EPL matches from {config.DATASET_FILE.name}")
    print(f"Seasons: {seasons}\n")

    team_rows = one_row_per_team(matches)

    for n in config.LAST_N_MATCHES:
        data = build_dataset(matches, team_rows, n)
        save_path = config.DATA_DIR / f"df_ml_{n}.csv"
        data.to_csv(save_path, index=False)

        counts = data[config.TARGET].value_counts()
        print(f"df_ml_{n}: {len(data)} matches, {len(config.FEATURES)} features -> {save_path.name}")
        for value, name in zip(config.CLASS_VALUES, config.CLASS_NAMES):
            print(f"    {name:<11}: {counts.get(value, 0):4d}  ({counts.get(value, 0) / len(data):.1%})")
        print()


if __name__ == "__main__":
    main()
