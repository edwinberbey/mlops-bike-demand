from bike import config
from bike.data import load_hourly, slice_weeks, week_bounds
from bike.features import LEAKAGE, MODEL_FEATURES, split_xy


def test_no_leakage_in_features():
    assert not set(LEAKAGE) & set(MODEL_FEATURES)
    assert "instant" not in MODEL_FEATURES and "dteday" not in MODEL_FEATURES


def test_week_bounds_are_contiguous():
    _, end0 = week_bounds(0)
    start1, _ = week_bounds(1)
    assert end0 == start1


def test_v1_protocol_holdout_after_train():
    assert config.V1_HOLDOUT_WEEK >= config.V1_TRAIN_START_WEEK + config.TRAIN_WEEKS


def test_train_and_holdout_do_not_overlap(raw_dir):
    df, digest = load_hourly()
    assert len(digest) == 64
    train = slice_weeks(df, 0, 3)
    hold = slice_weeks(df, 3, 1)
    assert len(train) == 3 * 7 * 24 and len(hold) == 7 * 24
    assert train["timestamp"].max() < hold["timestamp"].min()


def test_split_xy_is_float(raw_dir):
    df, _ = load_hourly()
    X, y = split_xy(df)
    assert list(X.columns) == MODEL_FEATURES
    assert (X.dtypes == "float64").all() and y.dtype == "float64"
