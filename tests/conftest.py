import pytest

# Populated by pytest_configure before any tests run; read by setUpClass methods.
options = {}


def pytest_addoption(parser):
    parser.addoption(
        "--sql",
        default="bjc",
        choices=["bjc", "merative", "bjc_merative", "mimic-iv"],
        help="Dataset config name to use for real-data tests (default: bjc)",
    )
    parser.addoption(
        "--splits",
        default="test",
        choices=["test", "all"],
        help=(
            "Which MEDS splits to scan in real-data tests. "
            "'test' (default) uses only the held-out test split. "
            "'all' aggregates train + validation + test."
        ),
    )


def pytest_configure(config):
    try:
        options["sql"] = config.getoption("--sql")
    except ValueError:
        options["sql"] = "bjc"
    try:
        options["splits"] = config.getoption("--splits")
    except ValueError:
        options["splits"] = "test"