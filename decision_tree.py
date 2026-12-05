from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import f1_score


def tune_and_train(X_train, y_train, X_val, y_val, random_state: int = 42):
    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [4, 8, 12, 16, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    best_score, best_params, best_model = -1.0, None, None

    for params in ParameterGrid(param_grid):
        model = DecisionTreeClassifier(random_state=random_state, **params)
        model.fit(X_train, y_train)
        score = f1_score(y_val, model.predict(X_val), average="macro")
        if score > best_score:
            best_score, best_params, best_model = score, params, model

    return best_model, best_params, best_score


def predict(model, X):
    return model.predict(X)