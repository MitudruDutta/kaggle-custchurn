#!/usr/bin/env python3
"""
Customer Churn Prediction - V4 Pipeline
Focus: cleaner validation, native categorical handling, and a compact LGBM/XGB ensemble.
"""

from pathlib import Path
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")


def pprint(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "datasets"

N_FOLDS = 5
SEEDS = [42, 123]

BASE_CAT_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

EXTRA_CAT_COLS = [
    "tenure_band",
    "monthly_band",
    "total_band",
    "isp_contract",
    "isp_payment",
    "contract_payment",
    "isp_security",
    "isp_support",
    "contract_tenure_band",
]

SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CAT_COLS = BASE_CAT_COLS + EXTRA_CAT_COLS


def engineer_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    combined = pd.concat(
        [
            train_df.assign(_dataset="train"),
            test_df.assign(_dataset="test"),
        ],
        axis=0,
        ignore_index=True,
    )

    d = combined.copy()

    d["partner_yes"] = (d["Partner"] == "Yes").astype("int8")
    d["dependents_yes"] = (d["Dependents"] == "Yes").astype("int8")
    d["phone_yes"] = (d["PhoneService"] == "Yes").astype("int8")
    d["paperless_yes"] = (d["PaperlessBilling"] == "Yes").astype("int8")
    d["is_monthly"] = (d["Contract"] == "Month-to-month").astype("int8")

    d["contract_ord"] = d["Contract"].map(
        {"Month-to-month": 0, "One year": 1, "Two year": 2}
    ).astype("int8")
    d["internet_ord"] = d["InternetService"].map(
        {"No": 0, "DSL": 1, "Fiber optic": 2}
    ).astype("int8")

    d["payment_auto"] = d["PaymentMethod"].str.contains(
        "automatic", case=False
    ).astype("int8")
    d["payment_echeck"] = (d["PaymentMethod"] == "Electronic check").astype("int8")
    d["multiple_lines_yes"] = (d["MultipleLines"] == "Yes").astype("int8")
    d["multiple_lines_none"] = (d["MultipleLines"] == "No phone service").astype("int8")

    yes_flags = pd.DataFrame({c: (d[c] == "Yes").astype("int8") for c in SERVICE_COLS})
    no_flags = pd.DataFrame({c: (d[c] == "No").astype("int8") for c in SERVICE_COLS})
    no_internet_flags = pd.DataFrame(
        {c: (d[c] == "No internet service").astype("int8") for c in SERVICE_COLS}
    )

    d["internet_service_yes_count"] = yes_flags.sum(axis=1).astype("int8")
    d["internet_service_no_count"] = no_flags.sum(axis=1).astype("int8")
    d["internet_service_na_count"] = no_internet_flags.sum(axis=1).astype("int8")
    d["security_yes_count"] = yes_flags[
        ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
    ].sum(axis=1).astype("int8")
    d["streaming_yes_count"] = yes_flags[
        ["StreamingTV", "StreamingMovies"]
    ].sum(axis=1).astype("int8")

    d["family_size"] = d["partner_yes"] + d["dependents_yes"]
    d["alone"] = ((d["partner_yes"] == 0) & (d["dependents_yes"] == 0)).astype("int8")

    d["tenure_log"] = np.log1p(d["tenure"])
    d["total_log"] = np.log1p(d["TotalCharges"])
    d["avg_monthly_charge"] = d["TotalCharges"] / np.maximum(d["tenure"], 1)
    d["charge_gap"] = d["MonthlyCharges"] - d["avg_monthly_charge"]
    d["charge_residual"] = d["TotalCharges"] - d["tenure"] * d["MonthlyCharges"]
    d["billing_months_equivalent"] = d["TotalCharges"] / np.maximum(
        d["MonthlyCharges"], 1
    )
    d["cost_per_active_service"] = d["MonthlyCharges"] / np.maximum(
        d["internet_service_yes_count"] + d["phone_yes"], 1
    )

    d["tenure_x_monthly"] = d["tenure"] * d["MonthlyCharges"]
    d["tenure_x_contract"] = d["tenure"] * d["contract_ord"]
    d["monthly_x_contract"] = d["MonthlyCharges"] * d["contract_ord"]
    d["tenure_x_services"] = d["tenure"] * d["internet_service_yes_count"]
    d["monthly_x_services"] = d["MonthlyCharges"] * d["internet_service_yes_count"]
    d["tenure_x_security"] = d["tenure"] * d["security_yes_count"]

    d["vulnerability_score"] = (
        d["internet_ord"] + d["payment_echeck"] + d["paperless_yes"] + d["is_monthly"]
    )
    d["stability_score"] = (
        d["contract_ord"] + d["payment_auto"] + d["security_yes_count"] + d["family_size"]
    )

    d["tenure_band"] = pd.cut(
        d["tenure"],
        bins=[-1, 0, 3, 6, 12, 24, 36, 48, 60, 72],
        labels=False,
    ).astype("int8")
    d["monthly_band"] = pd.cut(
        d["MonthlyCharges"],
        bins=[-np.inf, 20, 40, 60, 80, 100, np.inf],
        labels=False,
    ).astype("int8")
    d["total_band"] = pd.qcut(
        d["TotalCharges"].rank(method="first"),
        q=8,
        labels=False,
        duplicates="drop",
    ).astype("int8")

    d["isp_contract"] = d["InternetService"].astype(str) + "__" + d["Contract"].astype(str)
    d["isp_payment"] = (
        d["InternetService"].astype(str) + "__" + d["PaymentMethod"].astype(str)
    )
    d["contract_payment"] = (
        d["Contract"].astype(str) + "__" + d["PaymentMethod"].astype(str)
    )
    d["isp_security"] = (
        d["InternetService"].astype(str) + "__" + d["OnlineSecurity"].astype(str)
    )
    d["isp_support"] = (
        d["InternetService"].astype(str) + "__" + d["TechSupport"].astype(str)
    )
    d["contract_tenure_band"] = (
        d["Contract"].astype(str) + "__" + d["tenure_band"].astype(str)
    )

    for col in CAT_COLS:
        d[col] = d[col].astype("category")

    train_fe = d[d["_dataset"] == "train"].drop(columns="_dataset").reset_index(drop=True)
    test_fe = d[d["_dataset"] == "test"].drop(columns="_dataset").reset_index(drop=True)

    feature_cols = [c for c in train_fe.columns if c not in ["id", "Churn"]]
    return train_fe[feature_cols], test_fe[feature_cols]


def train_models(X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame):
    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.025,
        "num_leaves": 64,
        "max_depth": 10,
        "min_data_in_leaf": 80,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 1.5,
        "min_gain_to_split": 0.0,
        "verbose": -1,
        "n_jobs": -1,
    }

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 80,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "gamma": 0.05,
        "tree_method": "hist",
        "enable_categorical": True,
        "max_cat_to_onehot": 4,
        "verbosity": 0,
        "nthread": 8,
    }

    oof_lgb_all = np.zeros(len(X))
    oof_xgb_all = np.zeros(len(X))
    test_lgb_all = np.zeros(len(X_test))
    test_xgb_all = np.zeros(len(X_test))

    for seed_idx, seed in enumerate(SEEDS, 1):
        pprint(f"\n--- Seed {seed} ({seed_idx}/{len(SEEDS)}) ---")
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

        oof_lgb = np.zeros(len(X))
        oof_xgb = np.zeros(len(X))
        test_lgb = np.zeros(len(X_test))
        test_xgb = np.zeros(len(X_test))

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            X_tr = X.iloc[tr_idx]
            X_va = X.iloc[va_idx]
            y_tr = y[tr_idx]
            y_va = y[va_idx]

            lgb_model = lgb.LGBMClassifier(
                **lgb_params,
                n_estimators=2500,
                seed=seed,
            )
            lgb_model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric="auc",
                categorical_feature=CAT_COLS,
                callbacks=[
                    lgb.early_stopping(100, verbose=False),
                    lgb.log_evaluation(0),
                ],
            )
            pred_lgb = lgb_model.predict_proba(X_va)[:, 1]
            oof_lgb[va_idx] = pred_lgb
            test_lgb += lgb_model.predict_proba(X_test)[:, 1] / N_FOLDS

            xgb_model = xgb.XGBClassifier(
                **xgb_params,
                n_estimators=2000,
                random_state=seed,
                early_stopping_rounds=100,
            )
            xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            pred_xgb = xgb_model.predict_proba(X_va)[:, 1]
            oof_xgb[va_idx] = pred_xgb
            test_xgb += xgb_model.predict_proba(X_test)[:, 1] / N_FOLDS

            auc_lgb = roc_auc_score(y_va, pred_lgb)
            auc_xgb = roc_auc_score(y_va, pred_xgb)
            pprint(
                f"  Fold {fold:2d}/{N_FOLDS} - "
                f"LGB:{auc_lgb:.6f} XGB:{auc_xgb:.6f} "
                f"LGB_iter:{lgb_model.best_iteration_} XGB_iter:{xgb_model.best_iteration}"
            )

        seed_lgb_auc = roc_auc_score(y, oof_lgb)
        seed_xgb_auc = roc_auc_score(y, oof_xgb)
        pprint(f"  Seed {seed} OOF - LGB:{seed_lgb_auc:.6f} XGB:{seed_xgb_auc:.6f}")

        oof_lgb_all += oof_lgb / len(SEEDS)
        oof_xgb_all += oof_xgb / len(SEEDS)
        test_lgb_all += test_lgb / len(SEEDS)
        test_xgb_all += test_xgb / len(SEEDS)

    return oof_lgb_all, oof_xgb_all, test_lgb_all, test_xgb_all


def optimize_blend(y, oof_lgb, oof_xgb, test_lgb, test_xgb):
    best_weighted_score = -1.0
    best_weighted_w = 0.5
    for w in np.arange(0.0, 1.0001, 0.01):
        blend = w * oof_lgb + (1 - w) * oof_xgb
        score = roc_auc_score(y, blend)
        if score > best_weighted_score:
            best_weighted_score = score
            best_weighted_w = float(w)

    rank_lgb = pd.Series(oof_lgb).rank(method="average").to_numpy() / len(oof_lgb)
    rank_xgb = pd.Series(oof_xgb).rank(method="average").to_numpy() / len(oof_xgb)

    best_rank_score = -1.0
    best_rank_w = 0.5
    for w in np.arange(0.0, 1.0001, 0.01):
        blend = w * rank_lgb + (1 - w) * rank_xgb
        score = roc_auc_score(y, blend)
        if score > best_rank_score:
            best_rank_score = score
            best_rank_w = float(w)

    weighted_test_pred = best_weighted_w * test_lgb + (1 - best_weighted_w) * test_xgb
    test_rank_lgb = pd.Series(test_lgb).rank(method="average").to_numpy() / len(test_lgb)
    test_rank_xgb = pd.Series(test_xgb).rank(method="average").to_numpy() / len(test_xgb)
    rank_test_pred = best_rank_w * test_rank_lgb + (1 - best_rank_w) * test_rank_xgb

    rank_gain = best_rank_score - best_weighted_score

    pprint("\nBlend Search:")
    pprint(f"  Weighted best: LGB={best_weighted_w:.2f} XGB={1 - best_weighted_w:.2f} AUC={best_weighted_score:.6f}")
    pprint(f"  Rank best:     LGB={best_rank_w:.2f} XGB={1 - best_rank_w:.2f} AUC={best_rank_score:.6f}")

    if rank_gain > 1e-5:
        pprint("  >>> Using rank blend")
        final_pred = rank_test_pred
        final_auc = best_rank_score
        final_method = "rank"
    else:
        if rank_gain > 0:
            pprint("  >>> Rank edge is negligible; keeping weighted blend for stability")
        else:
            pprint("  >>> Using weighted blend")
        final_pred = weighted_test_pred
        final_auc = best_weighted_score
        final_method = "weighted"

    return {
        "final_pred": final_pred,
        "final_auc": final_auc,
        "final_method": final_method,
        "weighted_pred": weighted_test_pred,
        "weighted_auc": best_weighted_score,
        "rank_pred": rank_test_pred,
        "rank_auc": best_rank_score,
    }


def main():
    pprint("=" * 72)
    pprint("LOADING DATA")
    pprint("=" * 72)

    train = pd.read_csv(BASE / "train.csv")
    test = pd.read_csv(BASE / "test.csv")
    sub = pd.read_csv(BASE / "sample_submission.csv")

    y = (train["Churn"] == "Yes").astype(int).to_numpy()

    pprint(f"Train: {train.shape}, Test: {test.shape}")
    pprint(f"Churn rate: {y.mean():.4f}")
    pprint("Validation design: 5-fold stratified CV, native categorical models, no target encoding.")

    pprint(f"\n{'=' * 72}")
    pprint("FEATURE ENGINEERING")
    pprint("=" * 72)
    X, X_test = engineer_features(train, test)
    pprint(f"Features: {X.shape[1]}")
    pprint(f"Categorical features: {len(CAT_COLS)}")
    pprint(f"X shape: {X.shape}, X_test shape: {X_test.shape}")

    pprint(f"\n{'=' * 72}")
    pprint(f"TRAINING {N_FOLDS}-FOLD x {len(SEEDS)} SEEDS x 2 MODELS")
    pprint("=" * 72)
    oof_lgb, oof_xgb, test_lgb, test_xgb = train_models(X, y, X_test)

    lgb_auc = roc_auc_score(y, oof_lgb)
    xgb_auc = roc_auc_score(y, oof_xgb)

    pprint(f"\n{'=' * 72}")
    pprint("OOF SCORES")
    pprint("=" * 72)
    pprint(f"LightGBM: {lgb_auc:.6f}")
    pprint(f"XGBoost:  {xgb_auc:.6f}")

    blend_result = optimize_blend(y, oof_lgb, oof_xgb, test_lgb, test_xgb)

    weighted_path = ROOT / "submission_v4_weighted.csv"
    rank_path = ROOT / "submission_v4_rank.csv"
    final_path = ROOT / "submission_v4.csv"

    sub["Churn"] = blend_result["weighted_pred"]
    sub.to_csv(weighted_path, index=False)

    sub["Churn"] = blend_result["rank_pred"]
    sub.to_csv(rank_path, index=False)

    sub["Churn"] = blend_result["final_pred"]
    sub.to_csv(final_path, index=False)

    pprint(f"\n{'=' * 72}")
    pprint("SUBMISSION")
    pprint("=" * 72)
    pprint(f"Final OOF AUC: {blend_result['final_auc']:.6f}")
    pprint(f"Blend selected: {blend_result['final_method']}")
    pprint(f"Final submission saved to: {final_path}")
    pprint(f"Weighted submission saved to: {weighted_path}")
    pprint(f"Rank submission saved to: {rank_path}")
    pprint(
        f"Prediction stats: mean={blend_result['final_pred'].mean():.4f} "
        f"std={blend_result['final_pred'].std():.4f} "
        f"min={blend_result['final_pred'].min():.6f} "
        f"max={blend_result['final_pred'].max():.6f}"
    )
    pprint("\nSample predictions:")
    pprint(sub.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
