"""
ml_tools.py - Tool registry for the CSE 445 Autonomous Local LLM ML Agent.

Baseline tools (from the assignment handout, Step 3.4):
    1. load_dataset_summary
    2. train_sklearn_model
    3. train_pytorch_mlp

New tools (Task 2.2):
    4. tune_hyperparameters          - GridSearchCV / RandomizedSearchCV for SVC and Decision Tree
    5. reduce_and_select_features    - PCA and Sequential Feature Selection pipelines
    6. train_deep_pytorch            - configurable deep net with Dropout, BatchNorm1d, LR scheduler

Benchmark tool (Task 2.3):
    7. cross_validate_models         - k-fold CV of several algorithms on several datasets,
                                       returns a Markdown summary table

Every tool takes simple JSON-friendly arguments and returns a JSON string.
Tools RAISE clear exceptions (ValueError, FloatingPointError) when the
arguments are wrong. The agent controller (react_agent.py) catches these,
turns them into an "Observation" with a hint, and the LLM retries with
corrected arguments (self-healing, Task 2.3).

Textbook reference: Raschka, Liu & Mirjalili, "Machine Learning with PyTorch
and Scikit-Learn" (Packt, 2022) - Ch. 3 (SVM, decision trees), Ch. 4
(sequential feature selection), Ch. 5 (PCA), Ch. 6 (pipelines, k-fold CV,
grid/random search), Ch. 12-13 (PyTorch, dropout, training).
"""

import json
import math
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import torch
import torch.nn as nn
import torch.optim as optim

SEED = 42
# Cross-entropy for <= 3 classes starts near ln(3)=1.1; a loss above this means divergence
LOSS_EXPLOSION_LIMIT = 100.0
DATASETS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _get_dataset(dataset_name):
    """Return the sklearn Bunch for a dataset, or raise a helpful ValueError."""
    name = str(dataset_name).lower().strip().replace(" ", "_").replace("-", "_")
    if name not in DATASETS:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Valid options: {list(DATASETS.keys())}"
        )
    return name, DATASETS[name]()


def _set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_jsonable(obj):
    """Convert numpy types inside dicts (e.g. best_params_) to plain Python."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), 6)
    return obj


# ===========================================================================
# 1-3. BASELINE TOOLS (Step 3.4 of the handout)
# ===========================================================================
def load_dataset_summary(dataset_name: str) -> str:
    """Loads a standard benchmark dataset and returns summary statistics."""
    name, data = _get_dataset(dataset_name)
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    counts = df["target"].value_counts().sort_index()
    return json.dumps({
        "dataset": name,
        "n_samples": int(df.shape[0]),
        "n_features": len(data.feature_names),
        "feature_names": list(data.feature_names),
        "classes": [str(c) for c in data.target_names],
        "class_counts": {str(data.target_names[i]): int(c) for i, c in counts.items()},
        "missing_values": int(df.isnull().sum().sum()),
    })


def train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> str:
    """Trains a Scikit-Learn model (decision_tree, logistic_regression, random_forest, svc)."""
    name, data = _get_dataset(dataset_name)
    test_size = float(test_size)
    if not 0.05 <= test_size <= 0.5:
        raise ValueError(f"test_size must be between 0.05 and 0.5, got {test_size}.")

    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=test_size,
        random_state=SEED, stratify=data.target)

    clf = _make_estimator(model_type)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    cv_scores = cross_val_score(clf, data.data, data.target,
                                cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    return json.dumps({
        "model": model_type,
        "dataset": name,
        "test_accuracy": round(float(acc), 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
    })


def train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50,
                      lr: float = 0.01) -> str:
    """Trains a PyTorch Multilayer Perceptron on the selected classification dataset."""
    name, data = _get_dataset(dataset_name)
    hidden_dim, epochs, lr = int(hidden_dim), int(epochs), float(lr)
    if hidden_dim < 1 or epochs < 1 or lr <= 0:
        raise ValueError("hidden_dim and epochs must be >= 1 and lr must be > 0.")
    _set_seed()

    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target)
    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-7
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_test, dtype=torch.float32)
    y_val_t = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(X_train.shape[1], hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, len(np.unique(data.target))))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        if not torch.isfinite(loss) or loss.item() > LOSS_EXPLOSION_LIMIT:
            raise FloatingPointError(
                f"NaN/Inf or exploding loss ({loss.item():.3g}) at epoch {epoch + 1} with lr={lr}. "
                f"The learning rate is too high - retry with a smaller lr (e.g. {lr / 10:g}).")
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        acc = (torch.argmax(model(X_val_t), dim=1) == y_val_t).float().mean().item()
    return json.dumps({
        "framework": "PyTorch", "dataset": name, "hidden_dim": hidden_dim,
        "epochs": epochs, "lr": lr, "final_loss": round(float(loss.item()), 4),
        "test_accuracy": round(acc, 4),
    })


# ===========================================================================
# 4. HYPERPARAMETER TUNING TOOL (Task 2.2.1)
# ===========================================================================
def _make_estimator(model_type):
    """Factory for scikit-learn estimators. SVC/LogReg/KNN are wrapped with scaling."""
    m = str(model_type).lower().strip().replace(" ", "_").replace("-", "_")
    aliases = {"svm": "svc", "kernel_svm": "svc", "rf": "random_forest",
               "logreg": "logistic_regression", "dt": "decision_tree", "tree": "decision_tree"}
    m = aliases.get(m, m)
    if m == "decision_tree":
        return DecisionTreeClassifier(max_depth=4, random_state=SEED)
    if m == "logistic_regression":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
    if m == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=SEED)
    if m == "svc":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", SVC(kernel="rbf", random_state=SEED))])
    if m == "knn":
        return Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())])
    raise ValueError(
        f"Unsupported model_type '{model_type}'. Valid options: "
        "['decision_tree', 'logistic_regression', 'random_forest', 'svc', 'knn']")


def tune_hyperparameters(dataset_name: str, model_type: str = "svc",
                         search_type: str = "grid", cv: int = 5, n_iter: int = 20) -> str:
    """
    Tunes an SVC (kernel SVM) or a Decision Tree with GridSearchCV or RandomizedSearchCV.

    Args:
        dataset_name: iris | wine | breast_cancer
        model_type:   svc | decision_tree
        search_type:  grid | random
        cv:           number of stratified CV folds (2-10)
        n_iter:       number of sampled settings (random search only)
    """
    name, data = _get_dataset(dataset_name)
    model_type = str(model_type).lower().strip()
    search_type = str(search_type).lower().strip()
    cv, n_iter = int(cv), int(n_iter)

    if model_type in ("svm", "kernel_svm"):
        model_type = "svc"
    if model_type not in ("svc", "decision_tree"):
        raise ValueError(f"tune_hyperparameters supports model_type 'svc' or "
                         f"'decision_tree', got '{model_type}'.")
    if search_type not in ("grid", "random"):
        raise ValueError(f"search_type must be 'grid' or 'random', got '{search_type}'.")
    min_class = int(np.bincount(data.target).min())
    if not 2 <= cv <= min(10, min_class):
        raise ValueError(f"cv must be between 2 and {min(10, min_class)}, got {cv}.")

    if model_type == "svc":
        estimator = Pipeline([("scaler", StandardScaler()),
                              ("clf", SVC(random_state=SEED))])
        if search_type == "grid":
            space = [
                {"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1, 10, 100]},
                {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10, 100],
                 "clf__gamma": [0.001, 0.01, 0.1, 1]},
            ]
        else:
            space = {"clf__kernel": ["linear", "rbf"],
                     "clf__C": loguniform(1e-2, 1e3),
                     "clf__gamma": loguniform(1e-4, 1e1)}
    else:
        estimator = DecisionTreeClassifier(random_state=SEED)
        if search_type == "grid":
            space = {"criterion": ["gini", "entropy"],
                     "max_depth": [2, 3, 4, 5, 6, None],
                     "min_samples_leaf": [1, 2, 5, 10]}
        else:
            space = {"criterion": ["gini", "entropy"],
                     "max_depth": randint(2, 12),
                     "min_samples_leaf": randint(1, 20)}

    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)
    if search_type == "grid":
        search = GridSearchCV(estimator, space, cv=folds, scoring="accuracy", n_jobs=-1)
    else:
        search = RandomizedSearchCV(estimator, space, n_iter=n_iter, cv=folds,
                                    scoring="accuracy", random_state=SEED, n_jobs=-1)

    # Hold out a test set so the reported test accuracy is not biased by tuning
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target)
    t0 = time.time()
    search.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    best_idx = search.best_index_
    best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    return json.dumps(_to_jsonable({
        "dataset": name,
        "model": model_type,
        "search_type": "GridSearchCV" if search_type == "grid" else "RandomizedSearchCV",
        "n_candidates_evaluated": len(search.cv_results_["params"]),
        "cv_folds": cv,
        "best_params": best_params,
        "best_cv_accuracy": round(float(search.best_score_), 4),
        "best_cv_std": round(float(search.cv_results_["std_test_score"][best_idx]), 4),
        "held_out_test_accuracy": round(float(search.score(X_te, y_te)), 4),
        "search_time_sec": round(elapsed, 2),
    }))


# ===========================================================================
# 5. FEATURE SELECTION & DIMENSIONALITY REDUCTION TOOL (Task 2.2.2)
# ===========================================================================
def reduce_and_select_features(dataset_name: str, method: str = "pca",
                               n_components: int = 2, direction: str = "forward",
                               classifier: str = "logistic_regression", cv: int = 5) -> str:
    """
    Builds a pipeline  StandardScaler -> [PCA | SequentialFeatureSelector] -> classifier
    and reports cross-validated accuracy, compared with the same classifier on all features.

    Args:
        dataset_name: iris | wine | breast_cancer
        method:       pca | sfs  (sequential feature selection)
        n_components: number of principal components (PCA) or features to keep (SFS).
                      Must be between 1 and the number of features in the dataset.
        direction:    forward | backward   (SFS only)
        classifier:   logistic_regression | knn | svc
        cv:           number of CV folds
    """
    name, data = _get_dataset(dataset_name)
    method = str(method).lower().strip()
    direction = str(direction).lower().strip()
    n_components, cv = int(n_components), int(cv)
    n_features = data.data.shape[1]

    if method not in ("pca", "sfs"):
        raise ValueError(f"method must be 'pca' or 'sfs', got '{method}'.")
    # Shape-mismatch guard: cannot keep more components/features than exist
    if not 1 <= n_components <= n_features:
        raise ValueError(
            f"Shape mismatch: n_components={n_components} but dataset '{name}' has only "
            f"{n_features} features. Choose a value between 1 and {n_features}.")
    if method == "sfs" and n_components == n_features:
        raise ValueError(
            f"For SFS, n_components must be smaller than the number of features "
            f"({n_features}); choose 1..{n_features - 1}.")
    if direction not in ("forward", "backward"):
        raise ValueError(f"direction must be 'forward' or 'backward', got '{direction}'.")

    base = {"logistic_regression": LogisticRegression(max_iter=2000, random_state=SEED),
            "knn": KNeighborsClassifier(n_neighbors=5),
            "svc": SVC(random_state=SEED)}
    clf_key = str(classifier).lower().strip()
    if clf_key not in base:
        raise ValueError(f"classifier must be one of {list(base)}, got '{classifier}'.")

    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)
    full_pipe = Pipeline([("scaler", StandardScaler()), ("clf", base[clf_key])])
    full_scores = cross_val_score(full_pipe, data.data, data.target, cv=folds)

    result = {"dataset": name, "method": method.upper(), "classifier": clf_key,
              "n_original_features": n_features, "n_kept": n_components}

    if method == "pca":
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("pca", PCA(n_components=n_components, random_state=SEED)),
                         ("clf", base[clf_key])])
        # Explained variance computed on the whole (scaled) dataset for reporting
        pca_full = PCA(random_state=SEED).fit(StandardScaler().fit_transform(data.data))
        evr = pca_full.explained_variance_ratio_
        result["explained_variance_ratio"] = [round(float(v), 4) for v in evr[:n_components]]
        result["cumulative_explained_variance"] = round(float(evr[:n_components].sum()), 4)
        result["components_for_95pct_variance"] = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
    else:
        sfs = SequentialFeatureSelector(base[clf_key], n_features_to_select=n_components,
                                        direction=direction, cv=folds, n_jobs=-1)
        pipe = Pipeline([("scaler", StandardScaler()), ("sfs", sfs), ("clf", base[clf_key])])
        pipe.fit(data.data, data.target)
        mask = pipe.named_steps["sfs"].get_support()
        result["direction"] = direction
        result["selected_features"] = [f for f, keep in zip(data.feature_names, mask) if keep]

    reduced_scores = cross_val_score(pipe, data.data, data.target, cv=folds)
    result.update({
        "cv_folds": cv,
        "cv_accuracy_reduced": round(float(reduced_scores.mean()), 4),
        "cv_std_reduced": round(float(reduced_scores.std()), 4),
        "cv_accuracy_all_features": round(float(full_scores.mean()), 4),
        "cv_std_all_features": round(float(full_scores.std()), 4),
        "accuracy_change": round(float(reduced_scores.mean() - full_scores.mean()), 4),
    })
    return json.dumps(result)


# ===========================================================================
# 6. DEEP PYTORCH CLASSIFIER WITH REGULARISATION (Task 2.2.3)
# ===========================================================================
class DeepClassifier(nn.Module):
    """
    Configurable deep MLP:
        [Linear -> BatchNorm1d -> ReLU -> Dropout] x len(hidden_dims) -> Linear
    """

    def __init__(self, in_dim, hidden_dims, n_classes, dropout=0.3, use_batchnorm=True):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_deep_pytorch(dataset_name: str, hidden_dims=None, dropout: float = 0.3,
                       use_batchnorm: bool = True, epochs: int = 100, lr: float = 0.001,
                       batch_size: int = 32, weight_decay: float = 1e-4,
                       scheduler: str = "step") -> str:
    """
    Trains a regularised deep PyTorch classifier with a train / validation / test split.

    Args:
        dataset_name:  iris | wine | breast_cancer
        hidden_dims:   list of hidden layer sizes, e.g. [64, 32]
        dropout:       dropout probability in [0, 0.9)
        use_batchnorm: add BatchNorm1d after each hidden Linear layer
        epochs:        training epochs
        lr:            initial learning rate for Adam
        batch_size:    mini-batch size (must be >= 2 when BatchNorm is used)
        weight_decay:  L2 penalty added by Adam
        scheduler:     step | cosine | plateau | none
    """
    name, data = _get_dataset(dataset_name)
    if hidden_dims is None:
        hidden_dims = [64, 32]
    if isinstance(hidden_dims, (int, float)):
        hidden_dims = [int(hidden_dims)]
    if isinstance(hidden_dims, str):
        hidden_dims = [int(x) for x in hidden_dims.strip("[]").split(",") if x.strip()]
    hidden_dims = [int(h) for h in hidden_dims]
    dropout, epochs, lr = float(dropout), int(epochs), float(lr)
    batch_size, weight_decay = int(batch_size), float(weight_decay)
    if isinstance(use_batchnorm, str):
        use_batchnorm = use_batchnorm.lower() in ("true", "1", "yes")
    scheduler = str(scheduler).lower().strip()

    # ---- Invalid-parameter guards (feed the self-healing loop) ----
    if not hidden_dims or any(h < 1 for h in hidden_dims):
        raise ValueError(f"hidden_dims must be a list of positive ints, got {hidden_dims}.")
    if not 0.0 <= dropout < 0.9:
        raise ValueError(f"Invalid dropout={dropout}. It must be in [0, 0.9); try 0.3.")
    if epochs < 1 or epochs > 2000:
        raise ValueError(f"epochs must be between 1 and 2000, got {epochs}.")
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}.")
    if use_batchnorm and batch_size < 2:
        raise ValueError("BatchNorm1d needs batch_size >= 2; use batch_size=16 or more.")
    if scheduler not in ("step", "cosine", "plateau", "none"):
        raise ValueError(f"scheduler must be step|cosine|plateau|none, got '{scheduler}'.")

    _set_seed()
    # 60 / 20 / 20 stratified split: train / validation / test
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, random_state=SEED, stratify=y_tmp)
    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(a) for a in (X_train, X_val, X_test))

    to_t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
    X_tr, y_tr = to_t(X_train), to_t(y_train, torch.long)
    X_va, y_va = to_t(X_val), to_t(y_val, torch.long)
    X_te, y_te = to_t(X_test), to_t(y_test, torch.long)

    n_classes = int(len(np.unique(data.target)))
    model = DeepClassifier(X_tr.shape[1], hidden_dims, n_classes, dropout, use_batchnorm)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if scheduler == "step":
        sched = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.5)
    elif scheduler == "cosine":
        sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler == "plateau":
        sched = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    else:
        sched = None

    def accuracy(X, y):
        model.eval()
        with torch.no_grad():
            return (model(X).argmax(1) == y).float().mean().item()

    best_val, best_state, best_epoch = -1.0, None, 0
    history = []
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr), generator=gen)
        epoch_loss = 0.0
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i:i + batch_size]
            if use_batchnorm and len(idx) < 2:      # BatchNorm cannot use a batch of 1
                continue
            optimizer.zero_grad()
            loss = criterion(model(X_tr[idx]), y_tr[idx])
            if not torch.isfinite(loss) or loss.item() > LOSS_EXPLOSION_LIMIT:
                raise FloatingPointError(
                    f"NaN/Inf or exploding loss ({loss.item():.3g}) at epoch {epoch} (lr={lr}). Training diverged - "
                    f"retry with a smaller lr such as {lr / 10:g}.")
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        epoch_loss /= len(X_tr)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_va), y_va).item()
        val_acc = accuracy(X_va, y_va)
        if sched is not None:
            sched.step(val_loss) if scheduler == "plateau" else sched.step()
        if val_acc > best_val:            # keep the best epoch on validation (early-stop style)
            best_val, best_epoch = val_acc, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            history.append({"epoch": epoch, "train_loss": round(epoch_loss, 4),
                            "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
                            "lr": round(optimizer.param_groups[0]["lr"], 6)})

    model.load_state_dict(best_state)
    return json.dumps({
        "framework": "PyTorch", "dataset": name,
        "architecture": f"{X_tr.shape[1]} -> " + " -> ".join(str(h) for h in hidden_dims)
                        + f" -> {n_classes}",
        "dropout": dropout, "batchnorm": bool(use_batchnorm),
        "weight_decay": weight_decay, "scheduler": scheduler,
        "epochs": epochs, "initial_lr": lr, "batch_size": batch_size,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val, 4),
        "train_accuracy": round(accuracy(X_tr, y_tr), 4),
        "test_accuracy": round(accuracy(X_te, y_te), 4),
        "history": history,
    })


# ===========================================================================
# 7. CROSS-VALIDATION BENCHMARK TOOL (Task 2.3)
# ===========================================================================
def _cv_pytorch_mlp(X, y, folds, hidden_dim=32, epochs=100, lr=0.01):
    """Manual stratified k-fold CV for a small PyTorch MLP (scaler fit per fold)."""
    scores = []
    for tr, te in folds.split(X, y):
        _set_seed()
        sc = StandardScaler().fit(X[tr])
        Xtr = torch.tensor(sc.transform(X[tr]), dtype=torch.float32)
        Xte = torch.tensor(sc.transform(X[te]), dtype=torch.float32)
        ytr, yte = torch.tensor(y[tr]), torch.tensor(y[te])
        net = nn.Sequential(nn.Linear(X.shape[1], hidden_dim), nn.ReLU(),
                            nn.Linear(hidden_dim, len(np.unique(y))))
        opt = optim.Adam(net.parameters(), lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xtr), ytr).backward()
            opt.step()
        with torch.no_grad():
            scores.append((net(Xte).argmax(1) == yte).float().mean().item())
    return np.array(scores)


def cross_validate_models(dataset_names=None, model_types=None, cv: int = 5) -> str:
    """
    Runs stratified k-fold cross-validation for every (dataset, model) pair and returns
    the results plus a ready-made Markdown summary table.

    Args:
        dataset_names: list, e.g. ["iris", "breast_cancer"]
        model_types:   list from: logistic_regression, random_forest, svc,
                       decision_tree, knn, pytorch_mlp
        cv:            number of folds
    """
    if dataset_names is None:
        dataset_names = ["iris", "breast_cancer"]
    if model_types is None:
        model_types = ["logistic_regression", "random_forest", "svc"]
    if isinstance(dataset_names, str):
        dataset_names = [d.strip() for d in dataset_names.strip("[]").split(",") if d.strip()]
    if isinstance(model_types, str):
        model_types = [m.strip() for m in model_types.strip("[]").split(",") if m.strip()]
    dataset_names = [str(d).strip(" '\"") for d in dataset_names]
    model_types = [str(m).strip(" '\"") for m in model_types]
    cv = int(cv)
    if not 2 <= cv <= 10:
        raise ValueError(f"cv must be between 2 and 10, got {cv}.")

    rows = []
    for ds in dataset_names:
        name, data = _get_dataset(ds)
        folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)
        for mt in model_types:
            t0 = time.time()
            if mt.lower().strip() in ("pytorch_mlp", "mlp", "pytorch"):
                scores = _cv_pytorch_mlp(data.data, data.target, folds)
                label = "pytorch_mlp"
            else:
                est = _make_estimator(mt)
                scores = cross_val_score(est, data.data, data.target, cv=folds)
                label = mt
            m, s = float(scores.mean()), float(scores.std(ddof=1))
            # 95% confidence interval using the t-distribution over the k folds
            from scipy.stats import t as t_dist
            half = t_dist.ppf(0.975, cv - 1) * s / math.sqrt(cv)
            rows.append({"dataset": name, "model": label,
                         "cv_mean": round(m, 4), "cv_std": round(s, 4),
                         "ci95_low": round(m - half, 4), "ci95_high": round(min(1.0, m + half), 4),
                         "fold_scores": [round(float(x), 4) for x in scores],
                         "time_sec": round(time.time() - t0, 2)})

    best = {}
    for r in rows:
        if r["dataset"] not in best or r["cv_mean"] > best[r["dataset"]]["cv_mean"]:
            best[r["dataset"]] = r

    lines = [f"| Dataset | Model | CV mean acc ({cv}-fold) | Std | 95% CI | Time (s) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        star = " **(best)**" if best[r["dataset"]] is r else ""
        lines.append(f"| {r['dataset']} | {r['model']}{star} | {r['cv_mean']:.4f} | "
                     f"{r['cv_std']:.4f} | [{r['ci95_low']:.3f}, {r['ci95_high']:.3f}] | "
                     f"{r['time_sec']:.2f} |")
    return json.dumps({"cv_folds": cv, "results": rows,
                       "best_per_dataset": {k: v["model"] for k, v in best.items()},
                       "markdown_table": "\n".join(lines)})


# ---------------------------------------------------------------------------
# Tool registry used by the agent controller
# ---------------------------------------------------------------------------
AVAILABLE_TOOLS = {
    "load_dataset_summary": load_dataset_summary,
    "train_sklearn_model": train_sklearn_model,
    "train_pytorch_mlp": train_pytorch_mlp,
    "tune_hyperparameters": tune_hyperparameters,
    "reduce_and_select_features": reduce_and_select_features,
    "train_deep_pytorch": train_deep_pytorch,
    "cross_validate_models": cross_validate_models,
}

# Short descriptions inserted into the LLM system prompt
TOOL_DESCRIPTIONS = """\
1. load_dataset_summary(dataset_name: str) -> dataset size, features, classes.
2. train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2)
   model_type: decision_tree | logistic_regression | random_forest | svc | knn
3. train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50, lr: float = 0.01)
4. tune_hyperparameters(dataset_name: str, model_type: str = "svc", search_type: str = "grid", cv: int = 5, n_iter: int = 20)
   model_type: svc | decision_tree ; search_type: grid | random
5. reduce_and_select_features(dataset_name: str, method: str = "pca", n_components: int = 2, direction: str = "forward", classifier: str = "logistic_regression", cv: int = 5)
   method: pca | sfs ; n_components must be <= number of features of the dataset
6. train_deep_pytorch(dataset_name: str, hidden_dims: list = [64, 32], dropout: float = 0.3, use_batchnorm: bool = true, epochs: int = 100, lr: float = 0.001, batch_size: int = 32, weight_decay: float = 0.0001, scheduler: str = "step")
   scheduler: step | cosine | plateau | none
7. cross_validate_models(dataset_names: list, model_types: list, cv: int = 5) -> k-fold CV results and a Markdown table.
   model_types: logistic_regression | random_forest | svc | decision_tree | knn | pytorch_mlp
Datasets available: iris (4 features), wine (13 features), breast_cancer (30 features)."""


if __name__ == "__main__":
    # Quick self-test of every tool
    print(load_dataset_summary("iris"))
    print(train_sklearn_model("wine", "random_forest"))
    print(train_pytorch_mlp("breast_cancer"))
    print(tune_hyperparameters("iris", "svc", "grid"))
    print(reduce_and_select_features("wine", "pca", 2))
    print(train_deep_pytorch("breast_cancer", [64, 32], epochs=60))
    print(json.loads(cross_validate_models(["iris", "wine"], ["svc", "random_forest"]))["markdown_table"])
