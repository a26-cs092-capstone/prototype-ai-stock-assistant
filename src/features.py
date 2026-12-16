from __future__ import annotations

TARGET = "target_stock_status_next_day"

# Kolom audit/target masa depan dan identitas yang tidak dipakai sebagai prediktor.
DROP_COLUMNS = [
    TARGET,
    "feature_date",
    "target_date",
    "ingredient_id",
    "ingredient_name",
    "target_days_of_stock_next_day",
    "target_label_basis_next_day",
]

CATEGORICAL_COLUMNS = [
    "category",
    "stock_unit",
    "current_stock_status",
    "current_label_basis",
    "source_status",
]


def split_xy(frame):
    """Pisahkan fitur dan target dari satu dataframe snapshot H+1."""
    if TARGET not in frame.columns:
        raise ValueError(f"kolom target {TARGET} tidak ditemukan")
    features = frame.drop(columns=[c for c in DROP_COLUMNS if c in frame.columns])
    return features, frame[TARGET]
