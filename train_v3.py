"""DeliverIQ V3 | Team 11 | A separate experiment that leaves V2 untouched.

Run from the existing DeliverIQ root with the supplied data in data/raw:
docker compose run --rm --no-deps --pull never train python train_v3.py
Add --repeat to run three more split seeds. The export always uses seed 42.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.core import FEATURES, REP, SUB, MOD, leaderboard, load, submit


def design(x):
    """Fixed checkout transforms. All coefficients are fitted inside each split."""
    a = np.column_stack([
        np.ones(len(x)), x.restaurant_prep_min - 15, x.festival_day,
        x.multiple_deliveries, x.rider_rating - 4.4,
        x.rider_experience_months / 30 - 1, x.restaurant_rating - 4,
        x["items"] - 3, x.order_hour.isin([13, 14, 20, 21, 22])
    ]).astype(float)
    # Reference groups are Clear, Low, Mumbai and motorbike.
    levels = {
        "weather": ["Cloudy", "Fog", "Rain", "Storm", "Unknown"],
        "traffic": ["Medium", "High", "Jam"],
        "city": ["Delhi", "Bengaluru", "Hyderabad", "Pune"],
        "vehicle": ["scooter", "e-bike", "bicycle"]
    }
    columns = [np.ones(len(x))]
    for field, values in levels.items():
        s = x[field].fillna("Unknown")
        columns.extend((s == val).to_numpy(dtype=float) for val in values)
    return a, np.column_stack(columns), x.distance_km.to_numpy(dtype=float)


def solve_step(x, residual, penalty, weights=None):
    w = np.ones(len(x)) if weights is None else weights
    gram = x.T @ (w[:, None] * x)
    return np.linalg.solve(gram + np.diag(penalty), x.T @ residual)


def fit_time(x, y):
    """Nonlinear least squares with a multiplicative minutes-per-km term."""
    a, b, d = design(x)
    p = a.shape[1]
    coef = np.zeros(p + b.shape[1])
    coef[p] = np.log(4)
    ridge = np.full(len(coef), 1e-5)
    ridge[0] = 1e-9
    for _ in range(12):
        road = d * np.exp(b @ coef[p:])
        error = y - a @ coef[:p] - road
        jac = np.column_stack([a, b * road[:, None]])
        step = solve_step(jac, error, ridge)
        coef += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return coef


def time_predict(x, coef):
    a, b, d = design(x)
    p = a.shape[1]
    return np.maximum(8, a @ coef[:p] + d * np.exp(b @ coef[p:]))


def risk_design(x, eta):
    # A proxy for schedule pressure, not an observed promise or actual lateness.
    gap = eta - x.restaurant_prep_min.to_numpy() - 3.5 * x.distance_km.to_numpy() - 19
    return np.column_stack([
        np.ones(len(x)), x.restaurant_rating - 4, x.rider_rating < 4, x.festival_day,
        expit(gap / 2.5), gap / 20, np.maximum(gap - 27, 0) / 15,
        x.weather.isin(["Storm", "Fog"])
    ]).astype(float)


def fit_risk(x, eta, labels):
    """L2 logistic regression by Newton updates. Tiny intercept damping improves stability."""
    z = risk_design(x, eta)
    beta = np.zeros(z.shape[1])
    reg = np.ones(len(beta))
    reg[0] = 1e-9
    for _ in range(23):
        prob = expit(np.clip(z @ beta, -30, 30))
        w = prob * (1 - prob)
        h = z.T @ (w[:, None] * z) + np.diag(reg)
        delta = np.linalg.solve(h, z.T @ (labels - prob) - reg * beta)
        beta += delta
        if np.max(np.abs(delta)) < 1e-8:
            break
    return beta


def splits(labels, seed):
    return StratifiedKFold(5, shuffle=True, random_state=seed).split(
        np.zeros(len(labels)), labels)


def cross_time(x, y, labels):
    """Never train the time estimator on the row receiving its risk feature."""
    eta = np.full(len(x), np.nan)
    for train, valid in splits(labels, 42):
        model = fit_time(x.iloc[train], y[train])
        eta[valid] = time_predict(x.iloc[valid], model)
    assert np.isfinite(eta).all()
    return eta


def assess(y, labels, minutes, prob):
    score_r2 = float(r2_score(y, minutes))
    auc = float(roc_auc_score(labels, prob))
    out = dict(R2=score_r2, MAE=float(mean_absolute_error(y, minutes)),
               RMSE=float(np.sqrt(np.mean((minutes - y)**2))), AUC=auc,
               AP=float(average_precision_score(labels, prob)),
               Brier=float(brier_score_loss(labels, prob)),
               score=float(leaderboard(score_r2, auc)))
    for cut in (0.50, 0.46):
        flag = prob >= cut
        out[f"threshold_{cut:.2f}"] = dict(
            accuracy=float(accuracy_score(labels, flag)),
            precision=float(precision_score(labels, flag, zero_division=0)),
            recall=float(recall_score(labels, flag, zero_division=0)),
            F1=float(f1_score(labels, flag, zero_division=0)),
            confusion_matrix=confusion_matrix(labels, flag).tolist())
    return out


def evaluate(x, y, labels, seed):
    eta = np.full(len(x), np.nan)
    prob = np.full(len(x), np.nan)
    fold_results = []
    for train, valid in splits(labels, seed):
        a, b = x.iloc[train], x.iloc[valid]
        eta_train = cross_time(a, y[train], labels[train])
        beta = fit_risk(a, eta_train, labels[train])
        eta[valid] = time_predict(b, fit_time(a, y[train]))
        prob[valid] = expit(risk_design(b, eta[valid]) @ beta)
        fold_results.append(assess(y[valid], labels[valid], eta[valid], prob[valid]))
    assert np.isfinite(eta).all() and np.isfinite(prob).all()
    return {"seed": seed, "pooled": assess(y, labels, eta, prob), "folds": fold_results}, eta


def predict_orders(frame, model):
    x = frame[FEATURES]
    eta = time_predict(x, np.asarray(model["eta"]))
    return eta, expit(risk_design(x, eta) @ np.asarray(model["risk"]))


def run():
    train, test, sample = load()
    x = train[FEATURES]
    y = train.delivery_min.to_numpy(dtype=float)
    labels = train.low_rating.to_numpy(dtype=int)
    runs = []
    seeds = [42, 17, 73, 123] if "--repeat" in sys.argv else [42]
    for seed in seeds:
        run_info, eta = evaluate(x, y, labels, seed)
        if seed == 42:
            train_eta = eta
        runs.append(run_info)
        print(json.dumps(run_info["pooled"], indent=2))
    model = {"eta": fit_time(x, y).tolist(),
             "risk": fit_risk(x, train_eta, labels).tolist()}
    t, p = predict_orders(test, model)
    for folder in (REP, SUB, MOD):
        folder.mkdir(exist_ok=True, parents=True)
    # Never apply the alert cutoff to the probability submitted for ROC-AUC.
    path = SUB / "submission_v3.csv"
    out = submit(sample, test.id, t, p, path)
    # Match the reference export precision, even for very short routes.
    out["delivery_min"] = out.delivery_min.map(lambda v: f"{v:.7f}")
    out["low_rating"] = out.low_rating.map(lambda v: f"{v:.10f}")
    out.to_csv(path, index=False)
    saved = pd.read_csv(path)
    assert len(saved) == 1500 and saved.id.equals(sample.id)
    assert saved.low_rating.between(0, 1).all()
    assert np.isfinite(saved.to_numpy()).all()
    model_file = MOD / "v3.json"
    model_file.write_text(json.dumps(model, indent=2))
    t2, p2 = predict_orders(test, json.loads(model_file.read_text()))
    np.testing.assert_allclose(t2, saved.delivery_min, atol=1e-6, rtol=0)
    np.testing.assert_allclose(p2, saved.low_rating, atol=1e-9, rtol=0)
    (REP / "report_v3.json").write_text(json.dumps(runs, indent=2))
    print("Saved", path, "with", len(saved), "orders. V2 is unchanged.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
