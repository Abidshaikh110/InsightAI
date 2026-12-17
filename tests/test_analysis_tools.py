
import pandas as pd
import pytest

from analysis_tools import (
    tool_overview,
    tool_aggregate,
    tool_value_counts,
    tool_filter_rows,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Product": ["Laptop", "Phone", "Laptop", "Tablet"],
        "Sales": [1000, 500, 1500, 700],
        "Region": ["North", "South", "North", "East"],
        "Discount": [10, 5, None, 8],
    })


def test_overview(sample_df):
    result = tool_overview(sample_df)

    assert result["rows"] == 4
    assert len(result["columns"]) == 4
    assert result["missing_by_column"]["Discount"] == 1


def test_aggregate_sum(sample_df):
    result = tool_aggregate(
        sample_df,
        {"column": "Sales", "operation": "sum"}
    )

    assert result["value"] == 3700


def test_aggregate_grouped_min_ascending(sample_df):
    result = tool_aggregate(
        sample_df,
        {
            "column": "Sales",
            "operation": "min",
            "group_by": "Region",
        }
    )

    values = [item["value"] for item in result["groups"]]

    assert values == sorted(values)


def test_aggregate_invalid_column(sample_df):
    result = tool_aggregate(
        sample_df,
        {"column": "Unknown", "operation": "sum"}
    )

    assert "error" in result


def test_aggregate_invalid_operation(sample_df):
    result = tool_aggregate(
        sample_df,
        {"column": "Sales", "operation": "invalid"}
    )

    assert "error" in result


def test_value_counts(sample_df):
    result = tool_value_counts(
        sample_df,
        {"column": "Product"}
    )

    assert result["values"][0]["value"] == "Laptop"
    assert result["values"][0]["count"] == 2


def test_filter_equals(sample_df):
    result = tool_filter_rows(
        sample_df,
        {
            "column": "Product",
            "operator": "equals",
            "value": "Laptop",
        }
    )

    assert result["matching_rows"] == 2


def test_filter_greater_than(sample_df):
    result = tool_filter_rows(
        sample_df,
        {
            "column": "Sales",
            "operator": "greater_than",
            "value": 700,
        }
    )

    assert result["matching_rows"] == 2


def test_filter_missing_values(sample_df):
    result = tool_filter_rows(
        sample_df,
        {
            "column": "Discount",
            "operator": "is_missing",
        }
    )

    assert result["matching_rows"] == 1


def test_filter_contains(sample_df):
    result = tool_filter_rows(
        sample_df,
        {
            "column": "Product",
            "operator": "contains",
            "value": "phone",
        }
    )

    assert result["matching_rows"] == 1


def test_filter_invalid_column(sample_df):
    result = tool_filter_rows(
        sample_df,
        {
            "column": "Unknown",
            "operator": "equals",
            "value": "test",
        }
    )

    assert "error" in result


def test_filter_invalid_operator(sample_df):
    result = tool_filter_rows(
        sample_df,
        {
            "column": "Sales",
            "operator": "invalid",
            "value": 100,
        }
    )

    assert "error" in result
