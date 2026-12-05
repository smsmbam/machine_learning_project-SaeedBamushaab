from sklearn.svm import SVC
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import f1_score


def tune_and_train(X_train, y_train, X_val, y_val, random_state: int = 42):
    param_grid = {
        "C": [0.1, 1.0, 10.0, 50.0],
        "kernel": ["linear", "rbf", "poly"],
        "gamma": ["scale", "auto"],
    }
    best_score, best_params, best_model = -1.0, None, None

    for params in ParameterGrid(param_grid):
        model = SVC(random_state=random_state, **params)
        model.fit(X_train, y_train)
        score = f1_score(y_val, model.predict(X_val), average="macro")
        if score > best_score:
            best_score, best_params, best_model = score, params, model

    return best_model, best_params, best_score


def predict(model, X):
    return model.predict(X)