import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler, TargetEncoder

from src.config import DataConfig


def load_deduplicated(cfg: DataConfig) -> pl.DataFrame:
    return pl.read_csv(cfg.raw_dir / cfg.raw_filename).unique(maintain_order=True)


def split(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    train_size: float,
    val_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    train_idx, tmp_idx, y_train, y_tmp = train_test_split(
        idx, y, test_size=1.0 - train_size, random_state=seed, stratify=y
    )
    val_ratio = val_size / (1.0 - train_size)
    val_idx, test_idx, _, _ = train_test_split(
        tmp_idx, y_tmp, test_size=1.0 - val_ratio, random_state=seed, stratify=y_tmp
    )
    return (
        x[train_idx],
        y[train_idx],
        x[val_idx],
        y[val_idx],
        x[test_idx],
        y[test_idx],
    )


def select_features(
    train: pd.DataFrame,
    y: pd.Series,
    cfg: DataConfig,
) -> tuple[list[str], list[tuple[str, float, float]]]:
    dropped: list[tuple[str, float, float]] = []
    for col in train.columns:
        top_frac = float(train[col].value_counts(normalize=True).iloc[0])
        if top_frac >= cfg.near_constant_threshold:
            corr = float(train[col].corr(y))
            if abs(corr) < cfg.correlation_threshold:
                dropped.append((col, round(top_frac, 4), round(corr, 4)))
    dropped_names = {d[0] for d in dropped}
    keep = [c for c in train.columns if c not in dropped_names]
    return keep, dropped


def build_preprocessor(
    train: pd.DataFrame,
    keep: list[str],
    cfg: DataConfig,
) -> tuple[ColumnTransformer, list[str], list[str], list[str]]:
    cat_cols = [c for c in keep if c in cfg.categorical_columns]
    num_cols = [c for c in keep if c not in cat_cols]
    skew = train[num_cols].skew()
    skewed_cols = [c for c in num_cols if abs(float(skew[c])) > cfg.skew_threshold]
    normal_cols = [c for c in num_cols if c not in skewed_cols]

    transformers: list[tuple] = []
    if cat_cols:
        transformers.append(
            (
                "target",
                TargetEncoder(
                    target_type="continuous",
                    smooth=cfg.target_encoding_smooth,
                    cv=cfg.target_encoding_cv,
                ),
                cat_cols,
            )
        )
    transformers.append(
        (
            "skewed",
            Pipeline(
                [
                    ("yeo", PowerTransformer(method="yeo-johnson", standardize=False)),
                    ("scaler", StandardScaler()),
                ]
            ),
            skewed_cols,
        )
    )
    transformers.append(("standard", StandardScaler(), normal_cols))

    preprocessor = ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=False
    )
    return preprocessor, cat_cols, skewed_cols, normal_cols


def anomaly_flag(
    train_num: np.ndarray,
    val_num: np.ndarray,
    test_num: np.ndarray,
    cfg: DataConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    iso = IsolationForest(
        random_state=cfg.random_state, contamination=cfg.anomaly_contamination, n_jobs=-1
    )
    iso.fit(train_num)
    train_a = (iso.predict(train_num) == -1).astype(np.int64)
    val_a = (iso.predict(val_num) == -1).astype(np.int64)
    test_a = (iso.predict(test_num) == -1).astype(np.int64)
    return train_a, val_a, test_a


def build_output(
    x: np.ndarray,
    anomaly: np.ndarray,
    y: np.ndarray,
    columns: list[str],
    cfg: DataConfig,
) -> pl.DataFrame:
    df = pl.from_numpy(x, schema=columns)
    return df.with_columns(
        pl.Series("anomaly", anomaly),
        pl.Series(cfg.target_column, y.astype(np.int64)),
    )


def prepare() -> None:
    cfg = DataConfig()
    df = load_deduplicated(cfg)
    names = [c for c in df.columns if c != cfg.target_column]
    x = df.select(names).to_numpy()
    y = df[cfg.target_column].to_numpy()

    x_train, y_train, x_val, y_val, x_test, y_test = split(
        x, y, cfg.random_state, cfg.train_size, cfg.val_size
    )
    print(f"split sizes: train {len(y_train)}, val {len(y_val)}, test {len(y_test)}")

    train_df = pd.DataFrame(x_train, columns=names)
    val_df = pd.DataFrame(x_val, columns=names)
    test_df = pd.DataFrame(x_test, columns=names)
    y_train_s = pd.Series(y_train, name=cfg.target_column)

    keep, dropped = select_features(train_df, y_train_s, cfg)
    print("dropped near-constant features:")
    for name, frac, corr in dropped:
        print(f"  {name}: top={frac}, corr={corr}")
    print(f"kept features ({len(keep)}): {keep}")

    preprocessor, cat_cols, skewed_cols, normal_cols = build_preprocessor(train_df, keep, cfg)
    print(f"categorical: {cat_cols}, skewed: {skewed_cols}, standard: {normal_cols}")

    train_num = train_df[keep].to_numpy()
    val_num = val_df[keep].to_numpy()
    test_num = test_df[keep].to_numpy()
    train_a, val_a, test_a = anomaly_flag(train_num, val_num, test_num, cfg)
    print(
        f"anomalies: train {train_a.sum()}/{len(train_a)}, "
        f"val {val_a.sum()}/{len(val_a)}, test {test_a.sum()}/{len(test_a)}"
    )

    preprocessor.fit(train_df[keep], y_train)
    columns = cat_cols + skewed_cols + normal_cols

    train_out = build_output(preprocessor.transform(train_df[keep]), train_a, y_train, columns, cfg)
    val_out = build_output(preprocessor.transform(val_df[keep]), val_a, y_val, columns, cfg)
    test_out = build_output(preprocessor.transform(test_df[keep]), test_a, y_test, columns, cfg)

    train_out.write_parquet(cfg.train_path)
    val_out.write_parquet(cfg.val_path)
    test_out.write_parquet(cfg.test_path)
    print(f"saved: {cfg.train_path}, {cfg.val_path}, {cfg.test_path}")
    print(f"train columns: {train_out.columns}")


def main() -> None:
    prepare()


if __name__ == "__main__":
    main()
