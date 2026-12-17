
"""Reusable pandas analysis tools for InsightAI."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

MAX_RESULT_ROWS = 100


def clean(value: Any) -> Any:
    """Convert pandas and numpy values into JSON-safe values."""
    if value is None or value is pd.NA:
        return None

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, float) and (
        math.isnan(value) or math.isinf(value)
    ):
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def tool_overview(df: pd.DataFrame, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return dataset dimensions, column information and numeric statistics."""
    numeric = df.select_dtypes(include="number")
    sample = df.head(5).astype(object).where(
        pd.notna(df.head(5)), None
    )

    return {
        "rows": int(len(df)),
        "columns": [
            {"name": name, "type": str(df[name].dtype)}
            for name in df.columns
        ],
        "missing_by_column": {
            name: int(count)
            for name, count in df.isna().sum().items()
        },
        "numeric_summary": (
            numeric.describe().round(4).to_dict()
            if not numeric.empty else {}
        ),
        "sample_rows": sample.to_dict("records"),
    }


def tool_aggregate(
    df: pd.DataFrame, args: dict[str, Any]
) -> dict[str, Any]:
    """Calculate an aggregate, optionally grouped by another column."""
    column = args.get("column")
    operation = args.get("operation")
    group_by = args.get("group_by")

    allowed = {
        "count", "sum", "mean", "median",
        "min", "max", "nunique"
    }

    if column not in df.columns:
        return {"error": f"Unknown column: {column}"}

    if operation not in allowed:
        return {
            "error": (
                "Operation must be one of: "
                + ", ".join(sorted(allowed))
            )
        }

    if (
        operation in {"sum", "mean", "median", "min", "max"}
        and not pd.api.types.is_numeric_dtype(df[column])
    ):
        return {
            "error": (
                f"{operation} requires a numeric column; "
                f"{column} is {df[column].dtype}."
            )
        }

    if group_by is not None and group_by not in df.columns:
        return {"error": f"Unknown group_by column: {group_by}"}

    try:
        if group_by:
            result = df.groupby(
                group_by, dropna=False
            )[column].agg(operation)

            ascending = operation == "min"
            result = result.sort_values(ascending=ascending)

            return {
                "operation": operation,
                "column": column,
                "group_by": group_by,
                "groups": [
                    {"group": clean(index), "value": clean(value)}
                    for index, value in result.head(100).items()
                ],
                "groups_returned": min(len(result), 100),
                "total_groups": int(len(result)),
                "sort_order": (
                    "ascending" if ascending else "descending"
                ),
            }

        value = df[column].agg(operation)

        return {
            "operation": operation,
            "column": column,
            "value": clean(value),
        }

    except Exception as exc:
        return {"error": f"Aggregation failed: {exc}"}


def tool_value_counts(
    df: pd.DataFrame, args: dict[str, Any]
) -> dict[str, Any]:
    """Return the most frequent values in a column."""
    column = args.get("column")
    limit = args.get("limit", 20)

    if column not in df.columns:
        return {"error": f"Unknown column: {column}"}

    try:
        limit = max(1, min(int(limit), 100))
    except (TypeError, ValueError):
        limit = 20

    counts = df[column].value_counts(
        dropna=False
    ).head(limit)

    return {
        "column": column,
        "values": [
            {"value": clean(index), "count": int(count)}
            for index, count in counts.items()
        ],
        "distinct_values": int(
            df[column].nunique(dropna=False)
        ),
    }


def tool_filter_rows(
    df: pd.DataFrame, args: dict[str, Any]
) -> dict[str, Any]:
    """Filter the full dataset using supported comparison operators."""
    column = args.get("column")
    operator = args.get("operator")
    value = args.get("value")

    if column not in df.columns:
        return {"error": f"Unknown column: {column}"}

    series = df[column]

    try:
        if operator == "equals":
            mask = (
                series.astype(str).str.casefold()
                == str(value).casefold()
            )

        elif operator == "contains":
            mask = series.astype(str).str.contains(
                str(value),
                case=False,
                na=False,
                regex=False,
            )

        elif operator in {
            "greater_than", "less_than", "at_least", "at_most"
        }:
            if not pd.api.types.is_numeric_dtype(series):
                return {
                    "error": (
                        "Numeric comparisons require a numeric column; "
                        f"{column} is {series.dtype}."
                    )
                }

            number = float(value)

            comparisons = {
                "greater_than": series > number,
                "less_than": series < number,
                "at_least": series >= number,
                "at_most": series <= number,
            }

            mask = comparisons[operator]

        elif operator == "is_missing":
            mask = series.isna()

        else:
            return {"error": "Unsupported filter operator."}

        matches = df.loc[mask.fillna(False)]
        limited = matches.head(MAX_RESULT_ROWS)

        rows = (
            limited.astype(object)
            .where(pd.notna(limited), None)
            .to_dict("records")
        )

        return {
            "matching_rows": int(len(matches)),
            "rows_returned": len(rows),
            "rows": rows,
            "truncated": len(matches) > MAX_RESULT_ROWS,
        }

    except (TypeError, ValueError) as exc:
        return {"error": f"Invalid filter value: {exc}"}

    except Exception as exc:
        return {"error": f"Filtering failed: {exc}"}
