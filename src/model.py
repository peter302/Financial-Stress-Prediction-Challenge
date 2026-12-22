import logging
import numpy as np
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score

from config.config import (
    ID_COL, TARGET_COL,
    LGBM_PARAMS, CV_SPLITS, EARLY_STOPPING_ROUNDS, RANDOM_STATE,
)

logger = logging.getLogger(__name__)


def train_and_evaluate(train_df, test_df, params=None):
    ignore  = [ID_COL, TARGET_COL]
    feats   = [c for c in train_df.columns if c not in ignore]

    X_train = train_df[feats].copy()
    y_train = train_df[TARGET_COL].copy()
    X_test  = test_df[[c for c in feats if c in test_df.columns]].copy()

    run_params = {**LGBM_PARAMS, **(params or {})}

    # record the settings and the shape of the data for this run
    mlflow.log_params(run_params)
    mlflow.log_params({
        "cv_splits": CV_SPLITS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "n_features": len(feats),
        "n_train_rows": len(X_train),
    })

    # flag imbalanced classes — the competition has ~15% positives so this shouldn't fire,
    # but good to know if the data ever changes
    pos_rate = y_train.mean()
    if pos_rate < 0.15 and "scale_pos_weight" not in (params or {}):
        spw = round((1 - pos_rate) / pos_rate, 2)
        logger.warning(
            f"Positive rate is {pos_rate:.2%}. "
            f"You might want to pass scale_pos_weight={spw} to help the model."
        )

    skf        = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_preds  = np.zeros(len(X_train))
    test_preds = np.zeros(len(X_test))
    best_iters = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[va_idx],  y_train.iloc[va_idx]

        clf = lgb.LGBMClassifier(**run_params)
        clf.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                lgb.log_evaluation(period=-1),
            ],
        )

        val_pred = clf.predict_proba(X_va)[:, 1]
        oof_preds[va_idx]  = val_pred
        test_preds        += clf.predict_proba(X_test)[:, 1] / CV_SPLITS
        best_iters.append(clf.best_iteration_)

        # competition metric: 0.6 * logloss + 0.4 * (1 - auc), lower is better
        ll    = log_loss(y_va, val_pred)
        auc   = roc_auc_score(y_va, val_pred)
        blend = 0.6 * ll + 0.4 * (1 - auc)
        logger.info(
            f"Fold {fold+1}/{CV_SPLITS}  "
            f"best_iter={clf.best_iteration_}  "
            f"logloss={ll:.5f}  auc={auc:.5f}  blend={blend:.5f}"
        )
        mlflow.log_metrics(
            {"fold_logloss": ll, "fold_auc": auc, "fold_blend": blend,
             "fold_best_iter": clf.best_iteration_},
            step=fold + 1,
        )

    ovr_ll    = log_loss(y_train, oof_preds)
    ovr_auc   = roc_auc_score(y_train, oof_preds)
    ovr_blend = 0.6 * ovr_ll + 0.4 * (1 - ovr_auc)

    logger.info(f"\nOOF  logloss={ovr_ll:.5f}  auc={ovr_auc:.5f}  blend={ovr_blend:.5f}")
    mlflow.log_metrics({"oof_logloss": ovr_ll, "oof_auc": ovr_auc, "oof_blend": ovr_blend})

    # one final model on all the training data, using the average best iteration
    # from the folds. This is the model we will register and serve later.
    final_params = {**run_params, "n_estimators": int(np.mean(best_iters))}
    final_clf = lgb.LGBMClassifier(**final_params)
    final_clf.fit(X_train, y_train)
    mlflow.lightgbm.log_model(final_clf, name="model", input_example=X_train.head(5))

    return oof_preds, test_preds
