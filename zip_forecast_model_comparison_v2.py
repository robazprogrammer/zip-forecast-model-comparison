"""
zip_forecast_model_comparison_v2.py
==================================

Standalone ZIP-code MLS sales forecast comparison script.

This playbook version is hardwired to use:

    playbook_dataset.csv

The dataset must be saved in the same folder as this Python script.

What it does:
  - Loads playbook_dataset.csv
  - Detects close-of-escrow date and ZIP code columns
  - Aggregates sales by ZIP and month
  - Uses 2021-2024 as training data
  - Uses 2025 as a holdout test year
  - Compares models using MAE, RMSE, MAPE, and annual forecast error
  - Selects the best model per ZIP based on the smallest 2025 absolute forecast error
  - Excludes models with unusable 2026 forecasts
  - Forecasts 2026 sales by ZIP
  - Saves an HTML report and CSV outputs

Usage:
    python zip_forecast_model_comparison_v2.py

Recommended dependencies:
    pip install pandas numpy statsmodels
"""

import argparse
import sys
import warnings
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    warnings.simplefilter("ignore", ConvergenceWarning)
except Exception:
    pass

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CITY_NAME = "Scottsdale MLS"
DATASET_FILENAME = "playbook_dataset.csv"

TRAIN_START = "2021-01-01"
TRAIN_END = "2024-12-01"
TEST_START = "2025-01-01"
TEST_END = "2025-12-01"

ANNUAL_YEARS = [2021, 2022, 2023, 2024, 2025]
FORECAST_YEAR = 2026
MIN_ZIP_SALES_TOTAL = 50

YEAR_WEIGHTS = {
    2021: 1.0,
    2022: 1.2,
    2023: 1.4,
    2024: 1.8,
    2025: 2.0,
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

@dataclass
class ForecastResult:
    zip_code: str
    model: str
    actual_2025: int
    predicted_2025: int
    abs_error: float
    annual_error_pct: float
    rmse: float
    mape: float
    forecast_2026: int
    status: str = "OK"


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    return next((c for c in candidates if c in df.columns), None)


def safe_mape(actual: float, predicted: float) -> float:
    if actual == 0:
        return np.nan
    return abs(actual - predicted) / actual * 100


def calc_metrics(actual: np.ndarray, predicted: np.ndarray) -> Tuple[float, float, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))

    nonzero = actual != 0

    if nonzero.sum() == 0:
        mape = np.nan
    else:
        mape = float(
            np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero]))
            * 100
        )

    return mae, rmse, mape


def month_range(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="MS")


# ---------------------------------------------------------------------------
# Data loading and aggregation
# ---------------------------------------------------------------------------

def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    date_cols = [
        "close_of_escrow_date",
        "close_date",
        "closing_date",
        "sold_date",
        "coe_date",
        "contract_date",
    ]

    date_col = find_col(df, date_cols)

    if date_col is None:
        raise ValueError(f"No date column found. Available columns: {list(df.columns)}")

    zip_cols = [
        "zip",
        "zip_code",
        "postal_code",
        "zipcode",
    ]

    zip_col = find_col(df, zip_cols)

    if zip_col is None:
        raise ValueError(f"No ZIP code column found. Available columns: {list(df.columns)}")

    df["sold_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df["zip_code"] = df[zip_col].astype(str).str.extract(r"(\d{5})")[0]

    df = df.dropna(subset=["sold_date", "zip_code"]).copy()

    df["year"] = df["sold_date"].dt.year
    df["month"] = df["sold_date"].dt.to_period("M").dt.to_timestamp()

    return df[df["year"].between(2021, 2025)].copy()


def annual_actual_table(df: pd.DataFrame) -> pd.DataFrame:
    pivot = (
        df.groupby(["zip_code", "year"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=ANNUAL_YEARS, fill_value=0)
    )

    pivot = pivot[pivot.sum(axis=1) >= MIN_ZIP_SALES_TOTAL]

    return pivot


def monthly_series_for_zip(df: pd.DataFrame, zip_code: str) -> pd.Series:
    full_index = month_range(TRAIN_START, TEST_END)

    s = (
        df[df["zip_code"] == zip_code]
        .groupby("month")
        .size()
        .reindex(full_index, fill_value=0)
        .astype(float)
    )

    s.index.freq = "MS"

    return s


# ---------------------------------------------------------------------------
# Model 1: Annual weighted linear regression
# ---------------------------------------------------------------------------

def weighted_linear_forecast(year_counts: pd.Series, forecast_year: int) -> int:
    valid = year_counts.dropna()

    if len(valid) < 2:
        return int(round(valid.mean())) if len(valid) else 0

    x = np.array(valid.index, dtype=float)
    y = np.array(valid.values, dtype=float)
    w = np.array([YEAR_WEIGHTS.get(int(yr), 1.0) for yr in x])

    X = np.column_stack([np.ones_like(x), x])
    W = np.diag(w)

    try:
        beta = np.linalg.lstsq(X.T @ W @ X, X.T @ W @ y, rcond=None)[0]
        pred = beta[0] + beta[1] * forecast_year
    except np.linalg.LinAlgError:
        pred = float(valid.mean())

    return max(0, int(round(pred)))


def run_annual_wls(zip_code: str, annual_counts: pd.Series) -> ForecastResult:
    train_counts = annual_counts.loc[[2021, 2022, 2023, 2024]]
    actual_2025 = int(annual_counts.loc[2025])

    pred_2025 = weighted_linear_forecast(train_counts, 2025)
    forecast_2026 = weighted_linear_forecast(annual_counts.loc[ANNUAL_YEARS], 2026)

    abs_error = abs(actual_2025 - pred_2025)
    annual_error_pct = safe_mape(actual_2025, pred_2025)

    return ForecastResult(
        zip_code=zip_code,
        model="Weighted Linear Regression",
        actual_2025=actual_2025,
        predicted_2025=pred_2025,
        abs_error=abs_error,
        annual_error_pct=annual_error_pct,
        rmse=abs_error,
        mape=annual_error_pct,
        forecast_2026=forecast_2026,
    )


# ---------------------------------------------------------------------------
# Monthly model helpers
# ---------------------------------------------------------------------------

def monthly_train_test(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    train = series.loc[month_range(TRAIN_START, TRAIN_END)]
    test = series.loc[month_range(TEST_START, TEST_END)]

    return train, test


def clean_forecast_values(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0)

    return arr


def run_monthly_model(
    zip_code: str,
    model_name: str,
    series_2021_2025: pd.Series,
    fit_predict_func,
) -> ForecastResult:
    train, test = monthly_train_test(series_2021_2025)
    actual_2025 = int(test.sum())

    try:
        pred_2025_monthly = clean_forecast_values(fit_predict_func(train, 12))
        mae, rmse, mape = calc_metrics(test.values, pred_2025_monthly)

        pred_2025 = int(round(pred_2025_monthly.sum()))
        abs_error = abs(actual_2025 - pred_2025)
        annual_error_pct = safe_mape(actual_2025, pred_2025)

        all_train = series_2021_2025.loc[month_range(TRAIN_START, TEST_END)]
        forecast_2026_monthly = clean_forecast_values(fit_predict_func(all_train, 12))
        forecast_2026 = int(round(forecast_2026_monthly.sum()))

        status = "OK"

        if forecast_2026 <= 0:
            status = "EXCLUDED: unusable 2026 forecast"

        return ForecastResult(
            zip_code=zip_code,
            model=model_name,
            actual_2025=actual_2025,
            predicted_2025=pred_2025,
            abs_error=abs_error,
            annual_error_pct=annual_error_pct,
            rmse=rmse,
            mape=mape,
            forecast_2026=forecast_2026,
            status=status,
        )

    except Exception as e:
        return ForecastResult(
            zip_code=zip_code,
            model=model_name,
            actual_2025=actual_2025,
            predicted_2025=0,
            abs_error=np.nan,
            annual_error_pct=np.nan,
            rmse=np.nan,
            mape=np.nan,
            forecast_2026=0,
            status=f"FAILED: {type(e).__name__}: {e}",
        )


# ---------------------------------------------------------------------------
# Models 2-4: Holt-Winters, ARIMA, SARIMA
# ---------------------------------------------------------------------------

def holt_winters_forecast(train: pd.Series, steps: int) -> np.ndarray:
    if not STATSMODELS_AVAILABLE:
        raise ImportError("statsmodels is not installed")

    model = ExponentialSmoothing(
        train,
        trend="add",
        seasonal="add",
        seasonal_periods=12,
        initialization_method="estimated",
    )

    fitted = model.fit(optimized=True, use_brute=True)

    return fitted.forecast(steps).values


def arima_forecast(train: pd.Series, steps: int) -> np.ndarray:
    if not STATSMODELS_AVAILABLE:
        raise ImportError("statsmodels is not installed")

    model = ARIMA(train, order=(1, 1, 1))
    fitted = model.fit()

    return fitted.forecast(steps).values


def sarima_forecast(train: pd.Series, steps: int) -> np.ndarray:
    if not STATSMODELS_AVAILABLE:
        raise ImportError("statsmodels is not installed")

    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    fitted = model.fit(disp=False, maxiter=200)

    return fitted.forecast(steps).values


# ---------------------------------------------------------------------------
# Comparison engine
# ---------------------------------------------------------------------------

def compare_models(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    annual = annual_actual_table(df)
    zip_codes = annual.index.tolist()

    all_results: List[ForecastResult] = []

    for zip_code in zip_codes:
        annual_counts = annual.loc[zip_code]

        all_results.append(run_annual_wls(zip_code, annual_counts))

        monthly_series = monthly_series_for_zip(df, zip_code)

        all_results.append(
            run_monthly_model(
                zip_code,
                "Holt-Winters",
                monthly_series,
                holt_winters_forecast,
            )
        )

        all_results.append(
            run_monthly_model(
                zip_code,
                "ARIMA",
                monthly_series,
                arima_forecast,
            )
        )

        all_results.append(
            run_monthly_model(
                zip_code,
                "SARIMA",
                monthly_series,
                sarima_forecast,
            )
        )

    metrics = pd.DataFrame([r.__dict__ for r in all_results])

    valid_metrics = metrics[
        metrics["status"].eq("OK")
        & metrics["abs_error"].notna()
        & metrics["forecast_2026"].gt(0)
    ].copy()

    best_rows = (
        valid_metrics
        .sort_values(["zip_code", "abs_error", "annual_error_pct", "rmse"])
        .groupby("zip_code", as_index=False)
        .first()
    )

    summary = annual.copy()

    best_indexed = best_rows.set_index("zip_code")

    summary["Best Model"] = best_indexed["model"]
    summary["2025 Test Forecast"] = best_indexed["predicted_2025"].astype(int)
    summary["2025 Actual"] = best_indexed["actual_2025"].astype(int)
    summary["Abs Error"] = best_indexed["abs_error"].round(1)
    summary["Annual Error %"] = best_indexed["annual_error_pct"].round(2)
    summary["RMSE"] = best_indexed["rmse"].round(2)
    summary["MAPE %"] = best_indexed["mape"].round(2)
    summary[FORECAST_YEAR] = best_indexed["forecast_2026"].astype(int)

    totals = {}

    for year in ANNUAL_YEARS:
        totals[year] = int(summary[year].sum())

    totals["Best Model"] = "Mixed"
    totals["2025 Test Forecast"] = int(summary["2025 Test Forecast"].sum())
    totals["2025 Actual"] = int(summary["2025 Actual"].sum())
    totals["Abs Error"] = abs(
        totals["2025 Actual"] - totals["2025 Test Forecast"]
    )
    totals["Annual Error %"] = round(
        safe_mape(totals["2025 Actual"], totals["2025 Test Forecast"]),
        2,
    )

    # These are intentionally left blank in the TOTAL row because RMSE and MAPE
    # are model-level test metrics, not simple totals.
    totals["RMSE"] = np.nan
    totals["MAPE %"] = np.nan

    totals[FORECAST_YEAR] = int(summary[FORECAST_YEAR].sum())

    summary.loc["TOTAL"] = totals

    return summary, metrics, annual


# ---------------------------------------------------------------------------
# HTML output
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{city} ZIP Forecast Model Comparison</title>
<style>
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}

  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: #0f1117;
    padding: 28px;
    color: #e8eaf0;
  }}

  h1 {{
    font-size: 1.45rem;
    font-weight: 700;
    margin-bottom: 4px;
    color: #ffffff;
  }}

  p.subtitle {{
    color: #8b92a5;
    font-size: 0.9rem;
    margin-bottom: 18px;
    max-width: 1100px;
    line-height: 1.45;
  }}

  .card {{
    background: #1c1f2e;
    border-radius: 12px;
    border: 1px solid #2a2d3e;
    padding: 20px 24px;
    margin-bottom: 22px;
    overflow-x: auto;
  }}

  h2 {{
    font-size: 0.95rem;
    font-weight: 700;
    color: #a0a8bf;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 14px;
  }}

  table {{
    border-collapse: collapse;
    width: 100%;
    min-width: 980px;
  }}

  th {{
    background: #2a2d3e;
    color: #a0a8bf;
    padding: 10px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    text-align: right;
    white-space: nowrap;
  }}

  th:first-child,
  td:first-child {{
    text-align: left;
  }}

  td {{
    padding: 9px 12px;
    font-size: 0.84rem;
    text-align: right;
    border-bottom: 1px solid #2a2d3e;
    color: #e8eaf0;
    white-space: nowrap;
  }}

  tr:hover td {{
    background: #22263a;
  }}

  tr:last-child td {{
    background: #1e2235;
    font-weight: 700;
    color: #ffffff;
    border-top: 2px solid #60a5fa;
  }}

  td.forecast {{
    color: #fbbf24;
    font-weight: 700;
  }}

  td.model {{
    color: #93c5fd;
    font-weight: 600;
  }}

  .note {{
    font-size: 0.82rem;
    color: #8b92a5;
    line-height: 1.45;
    margin-top: 12px;
  }}
</style>
</head>
<body>
<h1>{city} ZIP Forecast Model Comparison</h1>

<p class="subtitle">
Actuals are based on closed transactions from 2021 through 2025.
Model testing trains on 2021 through 2024 and forecasts 2025.
The selected 2026 forecast uses the best-performing model for each ZIP code
based on the smallest 2025 forecast error.
</p>

<div class="card">
<h2>Best Model Forecast by ZIP</h2>
{summary_table}
<p class="note">
Absolute error is shown as transaction count error for the 2025 holdout.
Annual Error % compares the 2025 test forecast to actual 2025 closed sales.
RMSE and MAPE are model test metrics. They are left blank in the TOTAL row because
they are not simple totals.
</p>
</div>

<div class="card">
<h2>Full Model Test Results</h2>
{metrics_table}
</div>
</body>
</html>"""


def format_int(value) -> str:
    if pd.isna(value):
        return ""
    return f"{int(round(float(value))):,}"


def format_float(value, digits=2) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):,.{digits}f}"


def summary_to_html(summary: pd.DataFrame) -> str:
    columns = (
        ANNUAL_YEARS
        + [
            "Best Model",
            "2025 Test Forecast",
            "2025 Actual",
            "Abs Error",
            "Annual Error %",
            "RMSE",
            "MAPE %",
            FORECAST_YEAR,
        ]
    )

    header = "<th>ZIP Code</th>" + "".join(f"<th>{c}</th>" for c in columns)

    rows = []

    for idx, row in summary[columns].iterrows():
        cells = f"<td>{idx}</td>"

        for col in columns:
            value = row[col]

            if col == "Best Model":
                cells += f'<td class="model">{value}</td>'
            elif col == FORECAST_YEAR:
                cells += f'<td class="forecast">{format_int(value)}</td>'
            elif col in ["Abs Error", "Annual Error %", "RMSE", "MAPE %"]:
                cells += f"<td>{format_float(value)}</td>"
            elif isinstance(col, int) or col in ["2025 Test Forecast", "2025 Actual"]:
                cells += f"<td>{format_int(value)}</td>"
            else:
                cells += f"<td>{value}</td>"

        rows.append(f"<tr>{cells}</tr>")

    return (
        "<table>"
        "<thead>"
        f"<tr>{header}</tr>"
        "</thead>"
        "<tbody>"
        f"{''.join(rows)}"
        "</tbody>"
        "</table>"
    )


def metrics_to_html(metrics: pd.DataFrame) -> str:
    display = metrics.copy()

    display = display[
        [
            "zip_code",
            "model",
            "actual_2025",
            "predicted_2025",
            "abs_error",
            "annual_error_pct",
            "rmse",
            "mape",
            "forecast_2026",
            "status",
        ]
    ]

    display = display.sort_values(
        ["zip_code", "abs_error", "annual_error_pct", "model"],
        na_position="last",
    )

    header_labels = {
        "zip_code": "ZIP Code",
        "model": "Model",
        "actual_2025": "2025 Actual",
        "predicted_2025": "2025 Test Forecast",
        "abs_error": "Abs Error",
        "annual_error_pct": "Annual Error %",
        "rmse": "RMSE",
        "mape": "MAPE %",
        "forecast_2026": "2026 Forecast",
        "status": "Status",
    }

    header = "".join(f"<th>{header_labels[c]}</th>" for c in display.columns)

    rows = []

    for _, row in display.iterrows():
        cells = ""

        for col in display.columns:
            value = row[col]

            if col in ["actual_2025", "predicted_2025", "forecast_2026"]:
                cells += f"<td>{format_int(value)}</td>"
            elif col in ["abs_error", "annual_error_pct", "rmse", "mape"]:
                cells += f"<td>{format_float(value)}</td>"
            elif col == "model":
                cells += f'<td class="model">{value}</td>'
            else:
                cells += f"<td>{value}</td>"

        rows.append(f"<tr>{cells}</tr>")

    return (
        "<table>"
        "<thead>"
        f"<tr>{header}</tr>"
        "</thead>"
        "<tbody>"
        f"{''.join(rows)}"
        "</tbody>"
        "</table>"
    )


def build_html(summary: pd.DataFrame, metrics: pd.DataFrame) -> str:
    return HTML_TEMPLATE.format(
        city=CITY_NAME,
        summary_table=summary_to_html(summary),
        metrics_table=metrics_to_html(metrics),
    )


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="ZIP Forecast Model Comparison"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output HTML path. Default: zip_forecast_model_comparison.html next to the script.",
    )

    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Save the HTML report without opening it automatically.",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).parent
    csv_path = script_dir / DATASET_FILENAME

    if not csv_path.exists():
        sys.exit(f"❌ Dataset not found: {csv_path}")

    output_path = (
        Path(args.output)
        if args.output
        else script_dir / "zip_forecast_model_comparison.html"
    )

    metrics_csv_path = script_dir / "zip_forecast_model_metrics.csv"
    best_csv_path = script_dir / "zip_forecast_best_models.csv"

    print(f"\n📌 Using dataset: {csv_path.name}")
    print(f"Loading data from {csv_path} ...")

    df = load_data(csv_path)

    print(
        f"Loaded {len(df):,} closed transactions | "
        f"{df['zip_code'].nunique()} ZIP codes found"
    )

    if not STATSMODELS_AVAILABLE:
        print("\n⚠️ statsmodels is not installed.")
        print("Holt-Winters, ARIMA, and SARIMA will be skipped.")
        print("Install with: pip install statsmodels")

    print("\nRunning forecast comparison ...")

    summary, metrics, _ = compare_models(df)

    metrics.to_csv(metrics_csv_path, index=False)
    summary.to_csv(best_csv_path)

    html = build_html(summary, metrics)
    output_path.write_text(html, encoding="utf-8")

    if not args.no_open:
        try:
            webbrowser.open(output_path.resolve().as_uri())
        except Exception as exc:
            print(f"⚠️ Could not auto-open HTML report: {exc}")

    print("\nBest model forecast summary:")

    console_cols = [
        "Best Model",
        "2025 Test Forecast",
        "2025 Actual",
        "Abs Error",
        "Annual Error %",
        "MAPE %",
        FORECAST_YEAR,
    ]

    print(summary[console_cols].to_string())

    print(
        f"\nTotal selected-model projected {FORECAST_YEAR} sales: "
        f"{int(summary.loc['TOTAL', FORECAST_YEAR]):,}"
    )

    print(f"\nHTML report saved       → {output_path}")
    print(f"Model metrics CSV saved → {metrics_csv_path}")
    print(f"Best models CSV saved   → {best_csv_path}")


if __name__ == "__main__":
    main()
