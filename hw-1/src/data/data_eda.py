import polars as pl
from sklearn.ensemble import IsolationForest

from src.config import DataConfig


def load_raw(cfg: DataConfig) -> pl.DataFrame:
    return pl.read_csv(cfg.raw_dir / cfg.raw_filename)


def missing_report(df: pl.DataFrame) -> None:
    missing = df.null_count()
    total = int(missing.sum_horizontal().sum())
    print(f"missing total: {total}")
    if total > 0:
        cols = [c for c in df.columns if missing[c][0] > 0]
        print(f"columns with missing: {cols}")
    else:
        print("no missing values")


def duplicate_report(df: pl.DataFrame, target: str) -> None:
    groups = df.group_by(df.columns).len()
    distinct = groups.height
    extra_dup = df.height - distinct
    singletons = int(groups.filter(pl.col("len") == 1).height)
    repeated_rows = df.height - singletons
    print(f"distinct rows: {distinct}")
    print(f"duplicate copies (extra): {extra_dup} ({extra_dup / df.height:.3f})")
    print(f"rows in repeated groups: {repeated_rows} ({repeated_rows / df.height:.3f})")

    print("duplicates by class:")
    for label in sorted(df[target].unique().to_list()):
        sub = df.filter(pl.col(target) == label)
        sub_distinct = sub.group_by(sub.columns).len().height
        sub_dup = sub.height - sub_distinct
        frac = sub_dup / sub.height
        print(f"  class {label}: total {sub.height}, distinct {sub_distinct}")
        print(f"    extra dup {sub_dup} ({frac:.3f})")

    const_cols = [c for c in df.columns if df[c].n_unique() <= 1]
    print(f"constant columns: {const_cols}")


def low_variance_report(df: pl.DataFrame, target: str, threshold: float = 0.99) -> None:
    print("near-constant features (top value fraction):")
    for c in df.columns:
        if c == target:
            continue
        top = df[c].value_counts().sort("count", descending=True)["count"][0]
        frac = top / df.height
        if frac >= threshold:
            print(f"  {c}: {frac:.4f}")


def composition_report(df: pl.DataFrame, target: str) -> None:
    print(f"shape: {df.shape}")
    counts = df.group_by(target).len().sort(target)
    print("target distribution:")
    print(counts)
    total = df.height
    for row in counts.iter_rows():
        label, n = row[0], row[1]
        print(f"class {label}: {n} ({n / total:.3f})")

    binary_cols = []
    low_card_cols = []
    quant_cols = []
    for c in df.columns:
        if c == target:
            continue
        n_unique = df[c].n_unique()
        if n_unique == 2:
            binary_cols.append(c)
        elif df[c].dtype.is_integer() and n_unique <= 30:
            low_card_cols.append(c)
        else:
            quant_cols.append(c)

    print(f"binary features ({len(binary_cols)}): {binary_cols}")
    print(f"low-cardinality integer features ({len(low_card_cols)}): {low_card_cols}")
    print(f"quantitative features ({len(quant_cols)}): {quant_cols}")


def numeric_report(df: pl.DataFrame) -> None:
    print(df.describe())


def outlier_report(df: pl.DataFrame, target: str, seed: int) -> None:
    unique = df.unique()
    features = unique.drop(target).to_numpy()
    model = IsolationForest(random_state=seed, contamination="auto", n_jobs=-1)
    pred = model.fit_predict(features)
    n_anomaly = int((pred == -1).sum())
    n_normal = int((pred == 1).sum())
    total = int(pred.size)
    print(f"unique rows used: {total}")
    print(f"isolation forest anomalies: {n_anomaly} ({n_anomaly / total:.3f}), normal: {n_normal}")

    anom = unique.with_columns(pl.Series("anomaly", pred))
    grouped = anom.group_by(target).agg(
        pl.len().alias("total"),
        (pl.col("anomaly") == -1).sum().alias("anomaly"),
    )
    print("anomalies by class:")
    print(grouped)


def run_eda() -> None:
    cfg = DataConfig()
    df = load_raw(cfg)
    print("=== missing ===")
    missing_report(df)
    print("=== duplicates ===")
    duplicate_report(df, cfg.target_column)
    print("=== composition ===")
    composition_report(df, cfg.target_column)
    print("=== low variance ===")
    low_variance_report(df, cfg.target_column)
    print("=== numeric summary ===")
    numeric_report(df)
    print("=== outliers ===")
    outlier_report(df, cfg.target_column, cfg.random_state)


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()
