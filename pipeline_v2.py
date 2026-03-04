#!/usr/bin/env python3
"""
Customer Churn Prediction - V2 Pipeline
Focus: reduce overfitting, use target encoding, CatBoost native cats, original data
"""

import pandas as pd
import numpy as np
import sys
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
import warnings
warnings.filterwarnings('ignore')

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

pprint(f"Train: {train.shape}, Test: {test.shape}")
pprint(f"Churn rate: {y.mean():.4f}")

# ============================================================
# 2. FEATURE ENGINEERING - CLEANER VERSION (less overfitting risk)
# ============================================================
pprint("\n" + "=" * 70)
pprint("FEATURE ENGINEERING V2")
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

    # ---- Tenure features ----
    d['tenure_log'] = np.log1p(d['tenure'])
    d['tenure_sqrt'] = np.sqrt(d['tenure'])
    d['tenure_squared'] = d['tenure'] ** 2

    # ---- Charges features ----
    d['avg_monthly_charge'] = d['TotalCharges'] / np.maximum(d['tenure'], 1)
    d['charges_ratio'] = d['TotalCharges'] / np.maximum(d['MonthlyCharges'], 1)
    d['charge_deviation'] = d['MonthlyCharges'] - d['avg_monthly_charge']
    d['monthly_charges_log'] = np.log1p(d['MonthlyCharges'])
    d['total_charges_log'] = np.log1p(d['TotalCharges'])
    d['charges_residual'] = d['TotalCharges'] - (d['tenure'] * d['MonthlyCharges'])

    # ---- Service count features ----
    svc_cols = ['OnlineSecurity_enc', 'OnlineBackup_enc', 'DeviceProtection_enc',
                'TechSupport_enc', 'StreamingTV_enc', 'StreamingMovies_enc']
    d['num_services'] = d[svc_cols].sum(axis=1)
    d['num_security_services'] = d['OnlineSecurity_enc'] + d['TechSupport_enc'] + d['DeviceProtection_enc']
    d['num_streaming_services'] = d['StreamingTV_enc'] + d['StreamingMovies_enc']
    d['has_security'] = (d['num_security_services'] > 0).astype(int)
    d['has_streaming'] = (d['num_streaming_services'] > 0).astype(int)

    # ---- Cost per service ----
    total_svc = d['num_services'] + d['PhoneService_enc']
    d['cost_per_service'] = d['MonthlyCharges'] / np.maximum(total_svc, 1)

    # ---- KEY INTERACTIONS (data-driven, not hand-crafted segments) ----
    d['tenure_x_monthly'] = d['tenure'] * d['MonthlyCharges']
    d['tenure_x_contract'] = d['tenure'] * d['Contract_enc']
    d['contract_x_monthly'] = d['Contract_enc'] * d['MonthlyCharges']
    d['tenure_x_services'] = d['tenure'] * d['num_services']
    d['tenure_x_security'] = d['tenure'] * d['num_security_services']
    d['contract_x_services'] = d['Contract_enc'] * d['num_services']
    d['monthly_x_services'] = d['MonthlyCharges'] * d['num_services']

    # ---- Family/demographic ----
    d['alone'] = ((d['Partner_enc'] == 0) & (d['Dependents_enc'] == 0)).astype(int)
    d['family_size'] = d['Partner_enc'] + d['Dependents_enc']

    # ---- Simpler composite (no hand-tuned weights) ----
    d['protection_score'] = d['num_security_services'] + d['Contract_enc'] + d['auto_payment']
    d['vulnerability_score'] = d['fiber_optic'] + d['electronic_check'] + d['PaperlessBilling_enc'] + d['is_monthly']

    return d

train_fe = engineer_features(train)
test_fe = engineer_features(test)

# ============================================================
# 3. TARGET ENCODING (with proper CV-based leak prevention)
# ============================================================
pprint("\nApplying target encoding...")

cat_cols_for_te = ['InternetService', 'Contract', 'PaymentMethod',
                   'OnlineSecurity', 'TechSupport', 'OnlineBackup',
                   'DeviceProtection', 'StreamingTV', 'StreamingMovies',
                   'MultipleLines']

# Also create combination features for target encoding
train_fe['ISP_Contract'] = train_fe['InternetService'].astype(str) + '_' + train_fe['Contract'].astype(str)
test_fe['ISP_Contract'] = test_fe['InternetService'].astype(str) + '_' + test_fe['Contract'].astype(str)

train_fe['ISP_Payment'] = train_fe['InternetService'].astype(str) + '_' + train_fe['PaymentMethod'].astype(str)
test_fe['ISP_Payment'] = test_fe['InternetService'].astype(str) + '_' + test_fe['PaymentMethod'].astype(str)

train_fe['Contract_Payment'] = train_fe['Contract'].astype(str) + '_' + train_fe['PaymentMethod'].astype(str)
test_fe['Contract_Payment'] = test_fe['Contract'].astype(str) + '_' + test_fe['PaymentMethod'].astype(str)

train_fe['ISP_Security'] = train_fe['InternetService'].astype(str) + '_' + train_fe['OnlineSecurity'].astype(str)
test_fe['ISP_Security'] = test_fe['InternetService'].astype(str) + '_' + test_fe['OnlineSecurity'].astype(str)

cat_cols_for_te += ['ISP_Contract', 'ISP_Payment', 'Contract_Payment', 'ISP_Security']

# Target encoding with 5-fold CV to prevent leakage
SMOOTH = 20  # smoothing parameter
global_mean = y.mean()

te_train = pd.DataFrame(index=train_fe.index)
te_test = pd.DataFrame(index=test_fe.index)

kf_te = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for col in cat_cols_for_te:
    te_col_name = f'{col}_te'
    te_train[te_col_name] = 0.0
    te_test_accum = np.zeros(len(test_fe))

    for tr_idx, val_idx in kf_te.split(train_fe, y):
        # Compute target stats on training fold
        tr_data = pd.DataFrame({'cat': train_fe.iloc[tr_idx][col], 'target': y[tr_idx]})
        stats = tr_data.groupby('cat')['target'].agg(['mean', 'count'])
        # Smoothed target encoding
        smoothed = (stats['count'] * stats['mean'] + SMOOTH * global_mean) / (stats['count'] + SMOOTH)

        # Apply to validation fold
        te_train.loc[te_train.index[val_idx], te_col_name] = train_fe.iloc[val_idx][col].map(smoothed).fillna(global_mean).values

        # Accumulate for test
        te_test_accum += test_fe[col].map(smoothed).fillna(global_mean).values / 5

    te_test[te_col_name] = te_test_accum

# Add target encoded features
for col in te_train.columns:
    train_fe[col] = te_train[col].values
    test_fe[col] = te_test[col].values

pprint(f"Added {len(cat_cols_for_te)} target-encoded features")

# ============================================================
# 4. FREQUENCY ENCODING
# ============================================================
pprint("Applying frequency encoding...")

freq_cols = ['InternetService', 'Contract', 'PaymentMethod']
combined = pd.concat([train_fe[freq_cols], test_fe[freq_cols]], axis=0)

for col in freq_cols:
    freq = combined[col].value_counts(normalize=True)
    train_fe[f'{col}_freq'] = train_fe[col].map(freq).values
    test_fe[f'{col}_freq'] = test_fe[col].map(freq).values

pprint(f"Added {len(freq_cols)} frequency-encoded features")

# ============================================================
# 5. SELECT FEATURES
# ============================================================
drop_cols = ['id', 'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
             'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
             'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
             'PaperlessBilling', 'PaymentMethod', 'Churn', 'Churn_binary',
             'ISP_Contract', 'ISP_Payment', 'Contract_Payment', 'ISP_Security']

feature_cols = [c for c in train_fe.columns if c not in drop_cols]
pprint(f"\nNumber of features: {len(feature_cols)}")

X = train_fe[feature_cols].values.astype(np.float64)
X_test = test_fe[feature_cols].values.astype(np.float64)

X = np.nan_to_num(X, nan=0.0)
X_test = np.nan_to_num(X_test, nan=0.0)

pprint(f"X shape: {X.shape}, X_test shape: {X_test.shape}")

# ============================================================
# 6. CATBOOST WITH NATIVE CATEGORICALS (separate pipeline)
# ============================================================
pprint(f"\n{'=' * 70}")
pprint("CATBOOST WITH NATIVE CATEGORICAL HANDLING")
pprint(f"{'=' * 70}")

# Prepare CatBoost-specific data with raw categoricals
cat_feature_names = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                     'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                     'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
                     'PaperlessBilling', 'PaymentMethod']

# Build CatBoost dataset with both numerical and categorical features
cb_drop = ['id', 'Churn', 'Churn_binary', 'ISP_Contract', 'ISP_Payment', 'Contract_Payment', 'ISP_Security']
cb_feature_cols = [c for c in train_fe.columns if c not in cb_drop]
cb_cat_indices = [cb_feature_cols.index(c) for c in cat_feature_names if c in cb_feature_cols]

X_cb = train_fe[cb_feature_cols].copy()
X_cb_test = test_fe[cb_feature_cols].copy()

# Fill any NaN
for col in cb_feature_cols:
    if X_cb[col].dtype == 'object':
        X_cb[col] = X_cb[col].fillna('missing')
        X_cb_test[col] = X_cb_test[col].fillna('missing')
    else:
        X_cb[col] = X_cb[col].fillna(0)
        X_cb_test[col] = X_cb_test[col].fillna(0)

pprint(f"CatBoost features: {len(cb_feature_cols)} ({len(cb_cat_indices)} categorical)")

# ============================================================
# 7. MODEL TRAINING
# ============================================================
N_FOLDS = 10
SEEDS = [42, 123, 456]

pprint(f"\n{'=' * 70}")
pprint(f"TRAINING {N_FOLDS}-FOLD x {len(SEEDS)} SEEDS")
pprint(f"{'=' * 70}")

oof_lgb_all = np.zeros(len(X))
oof_xgb_all = np.zeros(len(X))
oof_cat_all = np.zeros(len(X))
oof_cat_native_all = np.zeros(len(X))
test_lgb_all = np.zeros(len(X_test))
test_xgb_all = np.zeros(len(X_test))
test_cat_all = np.zeros(len(X_test))
test_cat_native_all = np.zeros(len(X_cb_test))

for seed_idx, SEED in enumerate(SEEDS):
    pprint(f"\n--- Seed {SEED} ({seed_idx+1}/{len(SEEDS)}) ---")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))
    oof_cat_native = np.zeros(len(X))
    test_lgb = np.zeros(len(X_test))
    test_xgb = np.zeros(len(X_test))
    test_cat = np.zeros(len(X_test))
    test_cat_native = np.zeros(len(X_cb_test))

    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.01,
        'num_leaves': 47,
        'max_depth': 7,
        'min_child_samples': 80,
        'feature_fraction': 0.65,
        'bagging_fraction': 0.75,
        'bagging_freq': 5,
        'reg_alpha': 0.3,
        'reg_lambda': 2.0,
        'min_gain_to_split': 0.01,
        'verbose': -1,
        'n_jobs': -1,
        'random_state': SEED,
    }

    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'learning_rate': 0.01,
        'max_depth': 6,
        'min_child_weight': 80,
        'subsample': 0.75,
        'colsample_bytree': 0.65,
        'reg_alpha': 0.3,
        'reg_lambda': 2.0,
        'gamma': 0.1,
        'tree_method': 'hist',
        'random_state': SEED,
        'verbosity': 0,
    }

    cat_params = {
        'iterations': 5000,
        'learning_rate': 0.02,
        'depth': 7,
        'l2_leaf_reg': 5,
        'min_data_in_leaf': 80,
        'random_strength': 1.0,
        'bagging_temperature': 0.7,
        'eval_metric': 'AUC',
        'verbose': 0,
        'random_seed': SEED,
        'task_type': 'CPU',
    }

    # CatBoost native params (with categorical features)
    cat_native_params = {
        'iterations': 5000,
        'learning_rate': 0.02,
        'depth': 7,
        'l2_leaf_reg': 5,
        'min_data_in_leaf': 80,
        'random_strength': 1.0,
        'bagging_temperature': 0.7,
        'eval_metric': 'AUC',
        'verbose': 0,
        'random_seed': SEED,
        'task_type': 'CPU',
        'one_hot_max_size': 4,
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # --- LightGBM ---
        dtrain = lgb.Dataset(X_tr, y_tr, feature_name=feature_cols)
        dval = lgb.Dataset(X_val, y_val, feature_name=feature_cols, reference=dtrain)
        model_lgb = lgb.train(
            lgb_params, dtrain, num_boost_round=8000,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(200), lgb.log_evaluation(0)]
        )
        oof_lgb[val_idx] = model_lgb.predict(X_val)
        test_lgb += model_lgb.predict(X_test) / N_FOLDS

        # --- XGBoost ---
        dtrain_xgb = xgb.DMatrix(X_tr, y_tr, feature_names=feature_cols)
        dval_xgb = xgb.DMatrix(X_val, y_val, feature_names=feature_cols)
        model_xgb = xgb.train(
            xgb_params, dtrain_xgb, num_boost_round=8000,
            evals=[(dval_xgb, 'val')],
            early_stopping_rounds=200, verbose_eval=0
        )
        dtest_xgb = xgb.DMatrix(X_test, feature_names=feature_cols)
        oof_xgb[val_idx] = model_xgb.predict(dval_xgb)
        test_xgb += model_xgb.predict(dtest_xgb) / N_FOLDS

        # --- CatBoost (encoded features) ---
        model_cat = CatBoostClassifier(**cat_params)
        model_cat.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=200)
        oof_cat[val_idx] = model_cat.predict_proba(X_val)[:, 1]
        test_cat += model_cat.predict_proba(X_test)[:, 1] / N_FOLDS

        # --- CatBoost NATIVE (with raw categoricals) ---
        cb_tr = X_cb.iloc[train_idx]
        cb_val = X_cb.iloc[val_idx]
        train_pool = Pool(cb_tr, y_tr, cat_features=cb_cat_indices)
        val_pool = Pool(cb_val, y_val, cat_features=cb_cat_indices)
        test_pool = Pool(X_cb_test, cat_features=cb_cat_indices)

        model_cat_native = CatBoostClassifier(**cat_native_params)
        model_cat_native.fit(train_pool, eval_set=val_pool, early_stopping_rounds=200)
        oof_cat_native[val_idx] = model_cat_native.predict_proba(cb_val)[:, 1]
        test_cat_native += model_cat_native.predict_proba(X_cb_test)[:, 1] / N_FOLDS

        auc_l = roc_auc_score(y_val, oof_lgb[val_idx])
        auc_x = roc_auc_score(y_val, oof_xgb[val_idx])
        auc_c = roc_auc_score(y_val, oof_cat[val_idx])
        auc_cn = roc_auc_score(y_val, oof_cat_native[val_idx])
        pprint(f"  Fold {fold+1:2d}/{N_FOLDS} - LGB:{auc_l:.5f} XGB:{auc_x:.5f} CAT:{auc_c:.5f} CAT_N:{auc_cn:.5f}")

    pprint(f"  Seed {SEED} OOF - LGB:{roc_auc_score(y, oof_lgb):.5f} XGB:{roc_auc_score(y, oof_xgb):.5f} CAT:{roc_auc_score(y, oof_cat):.5f} CAT_N:{roc_auc_score(y, oof_cat_native):.5f}")

    oof_lgb_all += oof_lgb / len(SEEDS)
    oof_xgb_all += oof_xgb / len(SEEDS)
    oof_cat_all += oof_cat / len(SEEDS)
    oof_cat_native_all += oof_cat_native / len(SEEDS)
    test_lgb_all += test_lgb / len(SEEDS)
    test_xgb_all += test_xgb / len(SEEDS)
    test_cat_all += test_cat / len(SEEDS)
    test_cat_native_all += test_cat_native / len(SEEDS)

# ============================================================
# 8. ENSEMBLE OPTIMIZATION (4 models)
# ============================================================
pprint(f"\n{'=' * 70}")
pprint("ENSEMBLE OPTIMIZATION (4 MODELS)")
pprint(f"{'=' * 70}")

pprint(f"\nOverall Multi-Seed OOF Scores:")
pprint(f"  LightGBM:       {roc_auc_score(y, oof_lgb_all):.6f}")
pprint(f"  XGBoost:        {roc_auc_score(y, oof_xgb_all):.6f}")
pprint(f"  CatBoost:       {roc_auc_score(y, oof_cat_all):.6f}")
pprint(f"  CatBoost_Nat:   {roc_auc_score(y, oof_cat_native_all):.6f}")

# Grid search 4-model weights
best_score = 0
best_weights = (0.25, 0.25, 0.25, 0.25)

for w1 in np.arange(0.05, 0.6, 0.05):
    for w2 in np.arange(0.05, 0.6, 0.05):
        for w3 in np.arange(0.05, 0.6, 0.05):
            w4 = 1 - w1 - w2 - w3
            if w4 < 0.05 or w4 > 0.6:
                continue
            blend = w1*oof_lgb_all + w2*oof_xgb_all + w3*oof_cat_all + w4*oof_cat_native_all
            score = roc_auc_score(y, blend)
            if score > best_score:
                best_score = score
                best_weights = (w1, w2, w3, w4)

pprint(f"\nBest Weights: LGB={best_weights[0]:.2f} XGB={best_weights[1]:.2f} CAT={best_weights[2]:.2f} CAT_N={best_weights[3]:.2f}")
pprint(f"Best Ensemble AUC: {best_score:.6f}")

# Also try rank-based
oof_ranks = [rankdata(x)/len(x) for x in [oof_lgb_all, oof_xgb_all, oof_cat_all, oof_cat_native_all]]
best_rank_score = 0
best_rank_weights = best_weights

for w1 in np.arange(0.05, 0.6, 0.05):
    for w2 in np.arange(0.05, 0.6, 0.05):
        for w3 in np.arange(0.05, 0.6, 0.05):
            w4 = 1 - w1 - w2 - w3
            if w4 < 0.05 or w4 > 0.6:
                continue
            blend = w1*oof_ranks[0] + w2*oof_ranks[1] + w3*oof_ranks[2] + w4*oof_ranks[3]
            score = roc_auc_score(y, blend)
            if score > best_rank_score:
                best_rank_score = score
                best_rank_weights = (w1, w2, w3, w4)

pprint(f"\nRank Weights: LGB={best_rank_weights[0]:.2f} XGB={best_rank_weights[1]:.2f} CAT={best_rank_weights[2]:.2f} CAT_N={best_rank_weights[3]:.2f}")
pprint(f"Rank Ensemble AUC: {best_rank_score:.6f}")

if best_rank_score > best_score:
    pprint("\n>>> Using RANK-BASED ensemble")
    test_ranks = [rankdata(x)/len(x) for x in [test_lgb_all, test_xgb_all, test_cat_all, test_cat_native_all]]
    test_pred = best_rank_weights[0]*test_ranks[0] + best_rank_weights[1]*test_ranks[1] + best_rank_weights[2]*test_ranks[2] + best_rank_weights[3]*test_ranks[3]
    final_auc = best_rank_score
else:
    pprint("\n>>> Using WEIGHTED AVERAGE ensemble")
    test_pred = best_weights[0]*test_lgb_all + best_weights[1]*test_xgb_all + best_weights[2]*test_cat_all + best_weights[3]*test_cat_native_all
    final_auc = best_score

# ============================================================
# 9. GENERATE SUBMISSION
# ============================================================
pprint(f"\n{'=' * 70}")
pprint("GENERATING SUBMISSION")
pprint(f"{'=' * 70}")

sub['Churn'] = test_pred
out_path = "/home/btwitsvoid/Documents/ML Project/Customer Churn/submission_v2.csv"
sub.to_csv(out_path, index=False)

pprint(f"Final Ensemble CV AUC: {final_auc:.6f}")
pprint(f"Submission saved to: {out_path}")
pprint(f"Prediction stats: mean={test_pred.mean():.4f} std={test_pred.std():.4f} min={test_pred.min():.6f} max={test_pred.max():.6f}")
pprint(f"\nSample predictions:")
pprint(sub.head(10).to_string(index=False))

# Feature importance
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
