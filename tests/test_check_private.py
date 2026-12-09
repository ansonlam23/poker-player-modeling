import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_private", Path(__file__).resolve().parents[1] / "scripts" / "check_private.py"
)
check_private = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_private)


def test_blocks_data_paths_and_hand_files():
    blocked = [
        "data/pokernow/poker_now_log_x.csv",
        "data/raw/handhq_index.json",
        "results/actions.parquet",
        "notes/hand.phh",
        "something.phhs",
        "stuff.CSV",
        "x/data/y.txt",
    ]
    for path in blocked:
        assert check_private.BLOCKED_PATH.search(path), path


def test_allows_code_and_results():
    allowed = [
        "src/pokermodel/features.py",
        "results/figures/learning_curve.png",
        "results/exp1_metrics.json",
        "README.md",
        "tests/test_features.py",
        "src/pokermodel/dataset.py",
    ]
    for path in allowed:
        assert not check_private.BLOCKED_PATH.search(path), path


def test_player_tag_pattern_reads_pokernow_entries():
    entry = '"Some Name @ abc123XYZ" raises to 40'
    assert check_private.PLAYER_TAG.findall(entry) == [("Some Name", "abc123XYZ")]
