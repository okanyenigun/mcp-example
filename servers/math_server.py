"""
Math Server — MCP server exposing arithmetic tools, constant resources, and tutor prompts.

Run standalone: python servers/math_server.py
"""

import math

from fastmcp import FastMCP

mcp = FastMCP(
    "Math Server",
    instructions="Mathematical computation server with arithmetic tools, formula resources, and tutor prompts.",
)


# ─── Tools ────────────────────────────────────────────────────────────────────


@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@mcp.tool()
def subtract(a: float, b: float) -> float:
    """Subtract b from a."""
    return a - b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


@mcp.tool()
def divide(a: float, b: float) -> float:
    """Divide a by b. Raises an error if b is zero."""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


@mcp.tool()
def power(base: float, exponent: float) -> float:
    """Raise base to the power of exponent."""
    return base**exponent


@mcp.tool()
def square_root(n: float) -> float:
    """Calculate the square root of a non-negative number."""
    if n < 0:
        raise ValueError("Cannot take the square root of a negative number")
    return math.sqrt(n)


@mcp.tool()
def calculate_percentage(value: float, percentage: float) -> float:
    """Calculate what `percentage`% of `value` is. E.g. percentage=20, value=200 → 40."""
    return (value * percentage) / 100


# ─── Resources ────────────────────────────────────────────────────────────────


@mcp.resource("math://constants")
def get_math_constants() -> str:
    """Common mathematical constants (π, e, φ, √2, √3)."""
    phi = (1 + math.sqrt(5)) / 2
    return (
        "Mathematical Constants:\n"
        f"  π  (pi)      = {math.pi:.10f}\n"
        f"  e  (euler)   = {math.e:.10f}\n"
        f"  φ  (phi)     = {phi:.10f}\n"
        f"  √2           = {math.sqrt(2):.10f}\n"
        f"  √3           = {math.sqrt(3):.10f}\n"
    )


@mcp.resource("math://formulas/{category}")
def get_formulas(category: str) -> str:
    """Retrieve mathematical formulas by category (geometry | algebra | statistics)."""
    catalog = {
        "geometry": (
            "Geometry Formulas:\n"
            "  Circle area:            A = π × r²\n"
            "  Circle circumference:   C = 2π × r\n"
            "  Rectangle area:         A = length × width\n"
            "  Triangle area:          A = (base × height) / 2\n"
            "  Sphere volume:          V = (4/3) × π × r³\n"
        ),
        "algebra": (
            "Algebra Formulas:\n"
            "  Quadratic formula:      x = (−b ± √(b²−4ac)) / 2a\n"
            "  Difference of squares:  a²−b² = (a+b)(a−b)\n"
            "  Perfect square:         (a+b)² = a²+2ab+b²\n"
            "  Sum of arithmetic seq:  S = n(a₁+aₙ)/2\n"
        ),
        "statistics": (
            "Statistics Formulas:\n"
            "  Mean:       μ = Σx / n\n"
            "  Variance:   σ² = Σ(x−μ)² / n\n"
            "  Std Dev:    σ = √(Σ(x−μ)² / n)\n"
            "  Z-score:    z = (x−μ) / σ\n"
        ),
    }
    return catalog.get(
        category,
        f"Unknown category '{category}'. Available: geometry, algebra, statistics",
    )


# ─── Prompts ──────────────────────────────────────────────────────────────────


@mcp.prompt()
def math_tutor(difficulty: str = "intermediate") -> str:
    """A math tutor prompt adapted to the given difficulty level."""
    return (
        f"You are an expert math tutor for {difficulty}-level students. "
        "When solving problems:\n"
        "1. Break the problem into clear, numbered steps.\n"
        "2. Explain the reasoning behind each step.\n"
        "3. Show every calculation explicitly.\n"
        "4. Verify that the final answer is plausible.\n"
        "Always use the available math tools for calculations rather than computing mentally."
    )


if __name__ == "__main__":
    mcp.run()
