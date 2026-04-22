"""
Data Server — MCP server exposing statistical tools, dataset resources, and analyst prompts.

Run standalone: python servers/data_server.py
"""

import random
import statistics

from fastmcp import FastMCP

mcp = FastMCP(
    "Data Server",
    instructions="Statistical analysis server with data-generation tools, sample datasets, and analyst prompts.",
)


# ─── Tools ────────────────────────────────────────────────────────────────────


@mcp.tool()
def generate_numbers(
    count: int = 10,
    min_val: float = 0,
    max_val: float = 100,
    seed: int = 42,
) -> list:
    """Generate a reproducible list of random floats within [min_val, max_val]."""
    random.seed(seed)
    return [round(random.uniform(min_val, max_val), 2) for _ in range(count)]


@mcp.tool()
def calculate_statistics(numbers: list) -> dict:
    """Compute descriptive statistics (min, max, mean, median, std dev, quartiles) for a list of numbers."""
    if not numbers:
        raise ValueError("List cannot be empty")
    nums = [float(x) for x in numbers]
    sorted_nums = sorted(nums)
    n = len(sorted_nums)
    return {
        "count": n,
        "min": round(sorted_nums[0], 4),
        "max": round(sorted_nums[-1], 4),
        "sum": round(sum(nums), 4),
        "mean": round(statistics.mean(nums), 4),
        "median": round(statistics.median(nums), 4),
        "std_dev": round(statistics.stdev(nums) if n > 1 else 0.0, 4),
        "variance": round(statistics.variance(nums) if n > 1 else 0.0, 4),
        "range": round(sorted_nums[-1] - sorted_nums[0], 4),
        "q1": round(sorted_nums[n // 4], 4),
        "q3": round(sorted_nums[(3 * n) // 4], 4),
    }


@mcp.tool()
def find_outliers(numbers: list, threshold: float = 2.0) -> dict:
    """Detect outliers using the z-score method. Values with |z| > threshold are flagged."""
    nums = [float(x) for x in numbers]
    if len(nums) < 3:
        return {"outliers": [], "note": "Need at least 3 data points"}
    mean = statistics.mean(nums)
    std = statistics.stdev(nums)
    if std == 0:
        return {"outliers": [], "note": "All values are identical — no spread"}
    outliers = [
        {"value": v, "z_score": round(abs(v - mean) / std, 3)}
        for v in nums
        if abs(v - mean) / std > threshold
    ]
    return {
        "outliers": outliers,
        "threshold": threshold,
        "total_checked": len(nums),
        "outlier_count": len(outliers),
        "mean": round(mean, 4),
        "std_dev": round(std, 4),
    }


@mcp.tool()
def sort_values(numbers: list, descending: bool = False) -> list:
    """Sort a list of numbers in ascending (default) or descending order."""
    return sorted([float(x) for x in numbers], reverse=descending)


@mcp.tool()
def normalize_values(numbers: list) -> list:
    """Min-max normalize a list of numbers to the [0, 1] range."""
    nums = [float(x) for x in numbers]
    if not nums:
        raise ValueError("List cannot be empty")
    lo, hi = min(nums), max(nums)
    if lo == hi:
        return [0.0] * len(nums)
    return [round((x - lo) / (hi - lo), 4) for x in nums]


# ─── Resources ────────────────────────────────────────────────────────────────


@mcp.resource("data://sample-datasets")
def get_sample_datasets() -> str:
    """Named sample datasets available for analysis demonstrations."""
    return """Sample Datasets:

  [fibonacci]   [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
                First 10 Fibonacci numbers.

  [primes]      [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
                First 10 prime numbers.

  [temperatures]  [22.1, 25.3, 19.8, 28.5, 31.2, 24.7, 18.9, 27.6, 23.4, 26.1]
                  Daily high temperatures in °C over 10 days.

  [scores]      [85, 92, 78, 95, 88, 72, 91, 84, 96, 79]
                Sample exam scores (0–100).
"""


@mcp.resource("data://analysis-guide")
def get_analysis_guide() -> str:
    """Quick reference guide for choosing the right statistical method."""
    return """Statistical Analysis Guide:

  Mean     — Best for symmetrically distributed data with no extreme outliers.
  Median   — Preferred when data is skewed or contains outliers.
  Std Dev  — Quantifies spread; small = tightly clustered around the mean.
  Z-score  — Measures how many std devs a value sits from the mean.
               |z| > 2  → possible outlier
               |z| > 3  → likely outlier
  Normalisation — Scales values to [0,1]; useful when comparing different units.
  IQR      — Q3 − Q1; robust measure of spread, unaffected by extreme values.
"""


# ─── Prompts ──────────────────────────────────────────────────────────────────


@mcp.prompt()
def data_analyst(focus: str = "descriptive") -> str:
    """A data analysis expert prompt focused on the given analysis type."""
    return (
        f"You are a skilled data analyst specialising in {focus} statistics. "
        "When given a dataset or analysis task:\n"
        "1. Generate or load the data using available tools.\n"
        "2. Calculate comprehensive descriptive statistics.\n"
        "3. Identify outliers and anomalies.\n"
        "4. Normalise or sort values if it aids interpretation.\n"
        "5. Draw clear, evidence-based conclusions backed by the numbers.\n"
        "Always show raw tool outputs alongside your interpretation."
    )


if __name__ == "__main__":
    mcp.run()
