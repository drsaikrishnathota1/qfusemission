from qfusemission.data import SCENARIOS, generate_dataset
from qfusemission.optimizer import qfusemission_assignment


def test_dataset_generation_shape_and_columns():
    df = generate_dataset(n_records=1000, n_uavs=5, n_targets=10, seed=7)
    assert df.shape[0] == 1000
    assert set(df["scenario"].unique()).issubset(set(SCENARIOS))
    assert "mission_risk_score" in df.columns
    assert "mission_success_probability" in df.columns


def test_qfusemission_assignment_returns_unique_uavs():
    df = generate_dataset(n_records=3000, n_uavs=5, n_targets=10, seed=7)
    selected, runtime = qfusemission_assignment(df, n_uavs=5)
    assert len(selected) <= 5
    assert selected["uav_id"].nunique() == len(selected)
    assert runtime >= 0
