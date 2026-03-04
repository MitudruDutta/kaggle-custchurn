#!/usr/bin/env python3
"""
Customer Churn Prediction - Full Pipeline
Kaggle Playground Series March 2026
Metric: AUC-ROC
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import sys
import warnings
warnings.filterwarnings('ignore')

# Force unbuffered output
def pprint(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()

BASE = "/home/btwitsvoid/Documents/ML Project/Customer Churn/datasets"

# ============================================================
# 1. LOAD DATA
# ============================================================
pprint("=" * 70)
pprint("LOADING DATA")
pprint("=" * 70)
train = pd.read_csv(f"{BASE}/train.csv")
test = pd.read_csv(f"{BASE}/test.csv")
sub = pd.read_csv(f"{BASE}/sample_submission.csv")

train['Churn_binary'] = (train['Churn'] == 'Yes').astype(int)
y = train['Churn_binary'].values
test_ids = test['id'].values

pprint(f"Train: {train.shape}, Test: {test.shape}")
pprint(f"Churn rate: {y.mean():.4f} ({y.sum():,}/{len(y):,})")

# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================
pprint("\n" + "=" * 70)
pprint("FEATURE ENGINEERING")
pprint("=" * 70)

def engineer_features(df):
    d = df.copy()

    # ---- Binary encoding ----
    d['gender_enc'] = (d['gender'] == 'Male').astype(int)
    d['Partner_enc'] = (d['Partner'] == 'Yes').astype(int)
    d['Dependents_enc'] = (d['Dependents'] == 'Yes').astype(int)
    d['PhoneService_enc'] = (d['PhoneService'] == 'Yes').astype(int)
    d['PaperlessBilling_enc'] = (d['PaperlessBilling'] == 'Yes').astype(int)
    d['MultipleLines_enc'] = (d['MultipleLines'] == 'Yes').astype(int)

    # ---- Internet service ----
    d['has_internet'] = (d['InternetService'] != 'No').astype(int)
    d['fiber_optic'] = (d['InternetService'] == 'Fiber optic').astype(int)
    d['dsl'] = (d['InternetService'] == 'DSL').astype(int)

    # ---- Internet add-on services ----
    internet_services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                         'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in internet_services:
        d[f'{col}_enc'] = (d[col] == 'Yes').astype(int)

    # ---- Contract (ordinal) ----
    contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
    d['Contract_enc'] = d['Contract'].map(contract_map)
    d['is_monthly'] = (d['Contract'] == 'Month-to-month').astype(int)

    # ---- Payment method ----
    d['electronic_check'] = (d['PaymentMethod'] == 'Electronic check').astype(int)
    d['auto_payment'] = d['PaymentMethod'].apply(lambda x: 1 if 'automatic' in str(x).lower() else 0)
    d['mailed_check'] = (d['PaymentMethod'] == 'Mailed check').astype(int)

    # ============================================================
    # ADVANCED ENGINEERED FEATURES
    # ============================================================

    # ---- Tenure features ----
    d['tenure_squared'] = d['tenure'] ** 2
    d['tenure_log'] = np.log1p(d['tenure'])
    d['tenure_sqrt'] = np.sqrt(d['tenure'])
    d['is_new_customer'] = (d['tenure'] <= 6).astype(int)
    d['is_very_new'] = (d['tenure'] <= 3).astype(int)
    d['is_loyal'] = (d['tenure'] >= 48).astype(int)
    d['is_very_loyal'] = (d['tenure'] >= 60).astype(int)
    # Inflection points from analysis
    d['tenure_below_10pct'] = (d['tenure'] < 38).astype(int)  # churn drops below 10% at 38mo
    d['tenure_below_5pct'] = (d['tenure'] < 52).astype(int)   # churn drops below 5% at 52mo

    # ---- Charges features ----
    d['avg_monthly_charge'] = d['TotalCharges'] / np.maximum(d['tenure'], 1)
    d['charge_per_tenure'] = d['MonthlyCharges'] * d['tenure']
    d['charge_deviation'] = d['MonthlyCharges'] - d['avg_monthly_charge']
    d['charges_ratio'] = d['TotalCharges'] / np.maximum(d['MonthlyCharges'], 1)
    d['monthly_charges_log'] = np.log1p(d['MonthlyCharges'])
    d['total_charges_log'] = np.log1p(d['TotalCharges'])
    d['charges_residual'] = d['TotalCharges'] - d['charge_per_tenure']

    # ---- Service count features ----
    svc_cols = ['OnlineSecurity_enc', 'OnlineBackup_enc', 'DeviceProtection_enc',
                'TechSupport_enc', 'StreamingTV_enc', 'StreamingMovies_enc']
    d['num_services'] = d[svc_cols].sum(axis=1)
    d['num_security_services'] = d['OnlineSecurity_enc'] + d['TechSupport_enc'] + d['DeviceProtection_enc']
    d['num_streaming_services'] = d['StreamingTV_enc'] + d['StreamingMovies_enc']
    d['has_security'] = (d['num_security_services'] > 0).astype(int)
    d['has_streaming'] = (d['num_streaming_services'] > 0).astype(int)
    d['has_all_services'] = (d['num_services'] == 6).astype(int)
    d['has_no_services'] = (d['num_services'] == 0).astype(int)
    d['has_one_service'] = (d['num_services'] == 1).astype(int)

    # ---- Cost per service ----
    d['cost_per_service'] = d['MonthlyCharges'] / np.maximum(d['num_services'] + d['PhoneService_enc'], 1)
    d['cost_per_internet_svc'] = np.where(
        d['num_services'] > 0,
        d['MonthlyCharges'] / d['num_services'],
        d['MonthlyCharges']
    )

    # ============================================================
    # HIGH-VALUE INTERACTION FEATURES (from analysis)
    # ============================================================

    # Top interaction: tenure x MonthlyCharges (AUC=0.8835)
    d['tenure_x_monthly'] = d['tenure'] * d['MonthlyCharges']
    # tenure x Contract (AUC=0.8369)
    d['tenure_x_contract'] = d['tenure'] * d['Contract_enc']
    # Contract x MonthlyCharges (AUC=0.8633)
    d['contract_x_monthly'] = d['Contract_enc'] * d['MonthlyCharges']
    # tenure x services
    d['tenure_x_services'] = d['tenure'] * d['num_services']
    d['tenure_x_security'] = d['tenure'] * d['num_security_services']

    # ============================================================
    # HIGH-RISK SEGMENT FLAGS (from segment analysis)
    # ============================================================

    # 83.5% churn: New(<6mo) + HighCharge(>80)
    d['risk_new_expensive'] = ((d['tenure'] <= 6) & (d['MonthlyCharges'] > 80)).astype(int)
    # 76.8% churn: New + Fiber + Monthly
    d['risk_new_fiber_monthly'] = ((d['tenure'] <= 6) & (d['fiber_optic'] == 1) & (d['is_monthly'] == 1)).astype(int)
    # 65.5% churn: Senior + Monthly + Alone
    d['risk_senior_monthly_alone'] = ((d['SeniorCitizen'] == 1) & (d['is_monthly'] == 1) & (d['Partner_enc'] == 0)).astype(int)
    # 61.2% churn: Fiber + Monthly + Electronic
    d['risk_fiber_monthly_echeck'] = ((d['fiber_optic'] == 1) & (d['is_monthly'] == 1) & (d['electronic_check'] == 1)).astype(int)
    # 57.1% churn: Fiber + Monthly + NoSecurity
    d['risk_fiber_monthly_nosec'] = ((d['fiber_optic'] == 1) & (d['is_monthly'] == 1) & (d['OnlineSecurity_enc'] == 0)).astype(int)
    # 53.3% churn: Fiber + NoSupport + NoSecurity
    d['risk_fiber_no_protection'] = ((d['fiber_optic'] == 1) & (d['TechSupport_enc'] == 0) & (d['OnlineSecurity_enc'] == 0)).astype(int)

    # Low-risk segment flags
    d['safe_twoyear_auto'] = ((d['Contract_enc'] == 2) & (d['auto_payment'] == 1)).astype(int)
    d['safe_family_twoyear'] = ((d['Partner_enc'] == 1) & (d['Dependents_enc'] == 1) & (d['Contract_enc'] == 2)).astype(int)
    d['safe_twoyear_no_internet'] = ((d['Contract_enc'] == 2) & (d['has_internet'] == 0)).astype(int)

    # ---- Composite scores ----
    d['loyalty_score'] = (d['Contract_enc'] * 3 + d['tenure_log'] * 2 +
                          d['auto_payment'] * 2 + d['num_services'] * 0.5 +
                          d['Partner_enc'] + d['Dependents_enc'] -
                          d['PaperlessBilling_enc'] * 0.5)

    d['risk_score'] = (d['fiber_optic'] * 3 + d['electronic_check'] * 3 +
                       d['PaperlessBilling_enc'] * 2 + d['is_monthly'] * 4 +
                       d['SeniorCitizen'] * 2 -
                       d['num_security_services'] * 2 - d['tenure_log'] * 1.5 -
                       d['auto_payment'] * 2 - d['Contract_enc'] * 3)

    # ---- Dissatisfaction proxy ----
    # High charges + low tenure + fiber + no support = likely dissatisfied
    d['dissatisfaction'] = (d['MonthlyCharges'] / 120 * (1 - d['tenure']/72) *
                            d['fiber_optic'] * (1 - d['has_security']))

    # ---- MonthlyCharges relative position within InternetService group ----
    for isp, code in [('DSL', 1), ('Fiber optic', 2), ('No', 0)]:
        mask = d['InternetService'] == isp
        if mask.sum() > 0:
            mean_mc = d.loc[mask, 'MonthlyCharges'].mean()
            std_mc = d.loc[mask, 'MonthlyCharges'].std()
            if std_mc > 0:
                d.loc[mask, 'mc_zscore_within_isp'] = (d.loc[mask, 'MonthlyCharges'] - mean_mc) / std_mc
            else:
                d.loc[mask, 'mc_zscore_within_isp'] = 0
    d['mc_zscore_within_isp'] = d.get('mc_zscore_within_isp', 0)

    # ---- No partner, no dependents ----
    d['alone'] = ((d['Partner_enc'] == 0) & (d['Dependents_enc'] == 0)).astype(int)
    d['family_size'] = d['Partner_enc'] + d['Dependents_enc']

    return d

train_fe = engineer_features(train)
test_fe = engineer_features(test)

# ============================================================
# 3. SELECT FEATURES
# ============================================================
drop_cols = ['id', 'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
             'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
             'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
             'PaperlessBilling', 'PaymentMethod', 'Churn', 'Churn_binary']

feature_cols = [c for c in train_fe.columns if c not in drop_cols]
pprint(f"Number of features: {len(feature_cols)}")
pprint(f"Features: {feature_cols}")

X = train_fe[feature_cols].values.astype(np.float64)
X_test = test_fe[feature_cols].values.astype(np.float64)

# Check for NaN
nan_count = np.isnan(X).sum()
nan_test = np.isnan(X_test).sum()
pprint(f"NaN in train: {nan_count}, NaN in test: {nan_test}")
if nan_count > 0 or nan_test > 0:
    X = np.nan_to_num(X, nan=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0)
    pprint("NaN values filled with 0")

pprint(f"X shape: {X.shape}, X_test shape: {X_test.shape}")

# ============================================================
# 4. MODEL TRAINING - 10-FOLD CV
# ============================================================
N_FOLDS = 10
SEEDS = [42, 123, 456]  # Multi-seed for robustness

pprint(f"\n{'=' * 70}")
pprint(f"TRAINING {N_FOLDS}-FOLD x {len(SEEDS)} SEEDS")
pprint(f"{'=' * 70}")

# Storage
oof_lgb_all = np.zeros(len(X))
oof_xgb_all = np.zeros(len(X))
oof_cat_all = np.zeros(len(X))
test_lgb_all = np.zeros(len(X_test))
test_xgb_all = np.zeros(len(X_test))
test_cat_all = np.zeros(len(X_test))

for seed_idx, SEED in enumerate(SEEDS):
    pprint(f"\n--- Seed {SEED} ({seed_idx+1}/{len(SEEDS)}) ---")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))
    test_lgb = np.zeros(len(X_test))
    test_xgb = np.zeros(len(X_test))
    test_cat = np.zeros(len(X_test))

    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.015,
        'num_leaves': 63,
        'max_depth': 8,
        'min_child_samples': 50,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'verbose': -1,
        'n_jobs': -1,
        'random_state': SEED,
    }

    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'learning_rate': 0.015,
        'max_depth': 7,
        'min_child_weight': 50,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'tree_method': 'hist',
        'random_state': SEED,
        'verbosity': 0,
    }

    cat_params = {
        'iterations': 5000,
        'learning_rate': 0.03,
        'depth': 8,
        'l2_leaf_reg': 3,
        'min_data_in_leaf': 50,
        'random_strength': 0.5,
        'bagging_temperature': 0.8,
        'eval_metric': 'AUC',
        'verbose': 0,
        'random_seed': SEED,
        'task_type': 'CPU',
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # --- LightGBM ---
        dtrain = lgb.Dataset(X_tr, y_tr, feature_name=feature_cols)
        dval = lgb.Dataset(X_val, y_val, feature_name=feature_cols, reference=dtrain)
        model_lgb = lgb.train(
            lgb_params, dtrain, num_boost_round=6000,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)]
        )
        oof_lgb[val_idx] = model_lgb.predict(X_val)
        test_lgb += model_lgb.predict(X_test) / N_FOLDS

        # --- XGBoost ---
        dtrain_xgb = xgb.DMatrix(X_tr, y_tr, feature_names=feature_cols)
        dval_xgb = xgb.DMatrix(X_val, y_val, feature_names=feature_cols)
        model_xgb = xgb.train(
            xgb_params, dtrain_xgb, num_boost_round=6000,
            evals=[(dval_xgb, 'val')],
            early_stopping_rounds=150, verbose_eval=0
        )
        dtest_xgb = xgb.DMatrix(X_test, feature_names=feature_cols)
        oof_xgb[val_idx] = model_xgb.predict(dval_xgb)
        test_xgb += model_xgb.predict(dtest_xgb) / N_FOLDS

        # --- CatBoost ---
        model_cat = CatBoostClassifier(**cat_params)
        model_cat.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=150)
        oof_cat[val_idx] = model_cat.predict_proba(X_val)[:, 1]
        test_cat += model_cat.predict_proba(X_test)[:, 1] / N_FOLDS

        auc_l = roc_auc_score(y_val, oof_lgb[val_idx])
        auc_x = roc_auc_score(y_val, oof_xgb[val_idx])
        auc_c = roc_auc_score(y_val, oof_cat[val_idx])
        pprint(f"  Fold {fold+1:2d}/{N_FOLDS} - LGB:{auc_l:.5f} XGB:{auc_x:.5f} CAT:{auc_c:.5f}")

    auc_lgb_oof = roc_auc_score(y, oof_lgb)
    auc_xgb_oof = roc_auc_score(y, oof_xgb)
    auc_cat_oof = roc_auc_score(y, oof_cat)
    pprint(f"  Seed {SEED} OOF - LGB:{auc_lgb_oof:.5f} XGB:{auc_xgb_oof:.5f} CAT:{auc_cat_oof:.5f}")

    oof_lgb_all += oof_lgb / len(SEEDS)
    oof_xgb_all += oof_xgb / len(SEEDS)
    oof_cat_all += oof_cat / len(SEEDS)
    test_lgb_all += test_lgb / len(SEEDS)
    test_xgb_all += test_xgb / len(SEEDS)
    test_cat_all += test_cat / len(SEEDS)

# ============================================================
# 5. ENSEMBLE OPTIMIZATION
# ============================================================
pprint(f"\n{'=' * 70}")
pprint("ENSEMBLE OPTIMIZATION")
pprint(f"{'=' * 70}")

pprint(f"\nOverall Multi-Seed OOF Scores:")
pprint(f"  LightGBM:  {roc_auc_score(y, oof_lgb_all):.6f}")
pprint(f"  XGBoost:   {roc_auc_score(y, oof_xgb_all):.6f}")
pprint(f"  CatBoost:  {roc_auc_score(y, oof_cat_all):.6f}")

# Grid search ensemble weights
best_score = 0
best_weights = (1/3, 1/3, 1/3)

for w1 in np.arange(0.05, 0.90, 0.025):
    for w2 in np.arange(0.05, 0.90 - w1, 0.025):
        w3 = 1 - w1 - w2
        if w3 < 0.025:
            continue
        oof_blend = w1 * oof_lgb_all + w2 * oof_xgb_all + w3 * oof_cat_all
        score = roc_auc_score(y, oof_blend)
        if score > best_score:
            best_score = score
            best_weights = (w1, w2, w3)

pprint(f"\nBest Weights: LGB={best_weights[0]:.3f} XGB={best_weights[1]:.3f} CAT={best_weights[2]:.3f}")
pprint(f"Best Ensemble AUC: {best_score:.6f}")

# Also try rank-based ensemble
from scipy.stats import rankdata
oof_lgb_rank = rankdata(oof_lgb_all) / len(oof_lgb_all)
oof_xgb_rank = rankdata(oof_xgb_all) / len(oof_xgb_all)
oof_cat_rank = rankdata(oof_cat_all) / len(oof_cat_all)

best_rank_score = 0
best_rank_weights = (1/3, 1/3, 1/3)
for w1 in np.arange(0.05, 0.90, 0.025):
    for w2 in np.arange(0.05, 0.90 - w1, 0.025):
        w3 = 1 - w1 - w2
        if w3 < 0.025:
            continue
        oof_rank_blend = w1 * oof_lgb_rank + w2 * oof_xgb_rank + w3 * oof_cat_rank
        score = roc_auc_score(y, oof_rank_blend)
        if score > best_rank_score:
            best_rank_score = score
            best_rank_weights = (w1, w2, w3)

pprint(f"\nRank-based Weights: LGB={best_rank_weights[0]:.3f} XGB={best_rank_weights[1]:.3f} CAT={best_rank_weights[2]:.3f}")
pprint(f"Rank-based Ensemble AUC: {best_rank_score:.6f}")

# Use whichever ensemble is better
if best_rank_score > best_score:
    pprint("\n>>> Using RANK-BASED ensemble (better)")
    test_lgb_rank = rankdata(test_lgb_all) / len(test_lgb_all)
    test_xgb_rank = rankdata(test_xgb_all) / len(test_xgb_all)
    test_cat_rank = rankdata(test_cat_all) / len(test_cat_all)
    test_pred = best_rank_weights[0] * test_lgb_rank + best_rank_weights[1] * test_xgb_rank + best_rank_weights[2] * test_cat_rank
    final_auc = best_rank_score
else:
    pprint("\n>>> Using WEIGHTED AVERAGE ensemble (better)")
    test_pred = best_weights[0] * test_lgb_all + best_weights[1] * test_xgb_all + best_weights[2] * test_cat_all
    final_auc = best_score

# ============================================================
# 6. GENERATE SUBMISSION
# ============================================================
pprint(f"\n{'=' * 70}")
pprint("GENERATING SUBMISSION")
pprint(f"{'=' * 70}")

sub['Churn'] = test_pred
out_path = "/home/btwitsvoid/Documents/ML Project/Customer Churn/submission.csv"
sub.to_csv(out_path, index=False)

pprint(f"Final Ensemble CV AUC: {final_auc:.6f}")
pprint(f"Submission saved to: {out_path}")
pprint(f"Prediction stats: mean={test_pred.mean():.4f} std={test_pred.std():.4f} min={test_pred.min():.4f} max={test_pred.max():.4f}")
pprint(f"\nSample predictions:")
pprint(sub.head(10).to_string(index=False))

# ============================================================
# 7. FEATURE IMPORTANCE (last LGB model)
# ============================================================
pprint(f"\n{'=' * 70}")
pprint("TOP 25 FEATURE IMPORTANCES (LightGBM gain)")
pprint(f"{'=' * 70}")
imp = pd.DataFrame({'feature': feature_cols, 'importance': model_lgb.feature_importance(importance_type='gain')})
imp = imp.sort_values('importance', ascending=False)
for i, (_, row) in enumerate(imp.head(25).iterrows(), 1):
    bar = '█' * int(row['importance'] / imp['importance'].max() * 30)
    pprint(f"  {i:2d}. {row['feature']:40s} {row['importance']:>10.0f} {bar}")

pprint(f"\n{'=' * 70}")
pprint("DONE!")
pprint(f"{'=' * 70}")
