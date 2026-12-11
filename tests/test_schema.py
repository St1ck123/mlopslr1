import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.schema import validate_raw


def test_valid_rows_pass(wine_record):
    frame = pd.DataFrame([{**wine_record, "quality": 5}])
    pd.testing.assert_frame_equal(validate_raw(frame), frame)


def test_collects_multiple_violations(wine_record):
    frame = pd.DataFrame(
        [{**wine_record, "ph": 42.0, "quality": 5}, {**wine_record, "quality": -1}]
    )
    with pytest.raises(SchemaErrors) as err:
        validate_raw(frame)
    failures = err.value.failure_cases
    assert set(zip(failures["column"], failures["index"], strict=True)) == {
        ("ph", 0),
        ("quality", 1),
    }


@pytest.mark.parametrize(
    ("column", "bad"),
    [
        ("quality", 5.5),
        ("density", None),
        ("alcohol", "text"),
        ("total_sulfur_dioxide", 0.0),
    ],
)
def test_rejects_invalid_values(wine_record, column, bad):
    row = {**wine_record, "quality": 5, column: bad}
    with pytest.raises(SchemaErrors) as err:
        validate_raw(pd.DataFrame([row]))
    assert column in set(err.value.failure_cases["column"])


def test_quality_is_required(wine_record):
    with pytest.raises(SchemaErrors) as err:
        validate_raw(pd.DataFrame([wine_record]))
    assert "quality" in set(err.value.failure_cases["failure_case"])
