"""Guards the committed diagnostic tables and the script entry points."""

import ast
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def scripts():
    return sorted(ROOT.glob("*.py"))


def test_every_script_parses():
    found = scripts()
    assert found, "no scripts found"
    for path in found:
        ast.parse(path.read_text(), filename=str(path))


def test_scripts_read_the_data_root_from_the_environment():
    for path in scripts():
        text = path.read_text()
        assert "SQUAT_ROOT" in text, f"{path.name} should read the data root from SQUAT_ROOT"
        assert "/home/" not in text, f"{path.name} hardcodes an absolute home path"


def test_temporal_thirds_cover_three_regions_per_class():
    df = pd.read_csv(ROOT / "temporal_thirds_segment_diagnostics.csv")
    assert set(df["temporal_third"]) == {"early", "middle", "late"}
    assert set(df["class_name"]) == {"Correct", "Error-1", "Error-2"}
    assert df["n"].gt(0).all()
    assert df["wrong_recall"].between(0, 1).all()


def test_error1_is_weakest_in_the_middle_third():
    df = pd.read_csv(ROOT / "temporal_thirds_segment_diagnostics.csv")
    error1 = df[df["raw_label"] == 1].set_index("temporal_third")["wrong_recall"]
    assert error1["middle"] == error1.min(), "the README claims the middle third is weakest for Error-1"


def test_feature_tests_carry_a_multiple_testing_column():
    df = pd.read_csv(ROOT / "feature_tests_trial_level.csv")
    for column in ("feature", "comparison", "p_value", "q_bh", "auc_abs"):
        assert column in df.columns
    assert df["p_value"].between(0, 1).all()
    assert df["q_bh"].between(0, 1).all()
    # Benjamini-Hochberg q-values are never smaller than their p-values.
    assert (df["q_bh"] + 1e-12 >= df["p_value"]).all()


def test_error1_variability_is_one_row_per_subject():
    df = pd.read_csv(ROOT / "error1_subject_variability.csv")
    assert df["subject"].is_unique
    assert df["n_trials"].gt(0).all()
    assert df["recall"].between(0, 1).all()
