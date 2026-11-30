"""Shared LightGBM modeling helpers for backtesting, intervals, and SHAP."""

import lightgbm as lgb
import pandas as pd

from src.backtest import split_fold
from src.config import EXPORTS, HORIZON, SEED, TRAIN_START_D

STORES = [
    "CA_1", "CA_2", "CA_3", "CA_4",
    "TX_1", "TX_2", "TX_3",
    "WI_1", "WI_2", "WI_3",
]

CATS = [
    "item_id", "dept_id", "cat_id", "store_id", "state_id",
    "event_name_1", "event_type_1",
]

FEATURES = CATS + [
    "sell_price", "price_norm", "price_change_7d", "price_rel_dept",
    "dow", "dom", "month", "snap", "is_event",
    "lag_28", "lag_35", "lag_42", "lag_364",
    "rmean_7", "rmean_28", "rstd_28", "rmean_56",
]

BEST_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_estimators": 500,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}


def load_store(store_id: str) -> pd.DataFrame:
    """Load engineered feature table for a single store."""
    df = pd.read_parquet(EXPORTS / "features" / f"store_id={store_id}")
    if "store_id" not in df.columns:
        df["store_id"] = store_id
    return df


def fit_predict(
    df: pd.DataFrame,
    cutoff: int,
    params: dict,
    override: dict | None = None,
) -> tuple[lgb.LGBMRegressor, pd.DataFrame]:
    """Train LightGBM on [TRAIN_START_D, cutoff] and predict (cutoff, cutoff + HORIZON]."""
    p = {**params, **(override or {})}
    train, test = split_fold(df, cutoff=cutoff, train_start=TRAIN_START_D, horizon=HORIZON)
    train = train.copy()
    test = test.copy()
    for c in CATS:
        train[c] = train[c].astype("category")
        test[c] = test[c].astype("category")

    model = lgb.LGBMRegressor(**p)
    model.fit(train[FEATURES], train["sales"])
    test["yhat"] = model.predict(test[FEATURES]).clip(min=0)
    return model, test
