from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import f1_score


def tune_and_train(X_train, y_train, X_val, y_val, random_state: int = 42):
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", "log2"],
    }
    best_score, best_params, best_model = -1.0, None, None

    for params in ParameterGrid(param_grid):
        model = RandomForestClassifier(random_state=random_state, n_jobs=-1, **params)
        model.fit(X_train, y_train)
        score = f1_score(y_val, model.predict(X_val), average="macro")
        if score > best_score:
            best_score, best_params, best_model = score, params, model

    return best_model, best_params, best_score


def predict(model, X):
    return model.predict(X)