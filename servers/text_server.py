"""
Text Server — MCP server exposing text-processing tools, template resources, and analyst prompts.

Run standalone: python servers/text_server.py
"""

import re
from collections import Counter

from fastmcp import FastMCP

mcp = FastMCP(
    "Text Server",
    instructions="Text processing server with analysis tools, template resources, and analyst prompts.",
)


# ─── Tools ────────────────────────────────────────────────────────────────────


@mcp.tool()
def count_words(text: str) -> dict:
    """Count words, characters, and sentences in the given text."""
    words = text.split()
    sentences = [s for s in re.split(r"[.!?]+", text.strip()) if s.strip()]
    return {
        "word_count": len(words),
        "character_count": len(text),
        "character_count_no_spaces": len(text.replace(" ", "")),
        "sentence_count": len(sentences),
    }


@mcp.tool()
def word_frequency(text: str, top_n: int = 5) -> dict:
    """Return the top-N most frequent words in the text (case-insensitive)."""
    words = re.findall(r"\b\w+\b", text.lower())
    return dict(Counter(words).most_common(top_n))


@mcp.tool()
def reverse_text(text: str) -> str:
    """Reverse the given text character by character."""
    return text[::-1]


@mcp.tool()
def transform_case(text: str, mode: str = "upper") -> str:
    """Transform text case. Modes: upper | lower | title | sentence."""
    modes = {
        "upper": str.upper,
        "lower": str.lower,
        "title": str.title,
        "sentence": str.capitalize,
    }
    if mode not in modes:
        raise ValueError(
            f"Unknown mode '{mode}'. Choose: upper, lower, title, sentence"
        )
    return modes[mode](text)


@mcp.tool()
def find_and_replace(text: str, find: str, replace: str) -> str:
    """Replace all occurrences of `find` with `replace` in the text."""
    return text.replace(find, replace)


@mcp.tool()
def extract_emails(text: str) -> list:
    """Extract all email addresses found in the text."""
    pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    return re.findall(pattern, text)


@mcp.tool()
def count_vowels_consonants(text: str) -> dict:
    """Count vowels and consonants in the text."""
    clean = re.sub(r"[^a-zA-Z]", "", text)
    vowels = sum(1 for c in clean.lower() if c in "aeiou")
    return {
        "vowels": vowels,
        "consonants": len(clean) - vowels,
        "total_letters": len(clean),
    }


# ─── Resources ────────────────────────────────────────────────────────────────


@mcp.resource("text://templates")
def get_text_templates() -> str:
    """Common text templates for emails, reports, and log entries."""
    return """Available Text Templates:

  [Email]
    Subject: {subject}
    Dear {name},
    {body}
    Best regards, {sender}

  [Report]
    Title: {title}
    Date: {date}
    Summary: {summary}
    Details: {details}
    Conclusion: {conclusion}

  [Log Entry]
    [{timestamp}] [{level}] {message}  source={source}

  [Tweet]
    {message} #{hashtag1} #{hashtag2}
"""


@mcp.resource("text://stopwords")
def get_stopwords() -> str:
    """Common English stopwords useful for filtering text analysis."""
    stopwords = [
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "up",
        "about",
        "into",
        "through",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "i",
        "you",
        "he",
        "she",
        "we",
        "they",
        "me",
        "him",
        "her",
        "us",
        "them",
    ]
    return "Common English stopwords:\n" + ", ".join(stopwords)


# ─── Prompts ──────────────────────────────────────────────────────────────────


@mcp.prompt()
def text_analyst(analysis_type: str = "general") -> str:
    """A text analysis expert prompt for a given analysis type."""
    return (
        f"You are an expert text analyst specialising in {analysis_type} analysis. "
        "When analysing text:\n"
        "1. Use the available text tools to gather quantitative statistics.\n"
        "2. Identify patterns, anomalies, and key characteristics.\n"
        "3. Support every finding with numbers returned by the tools.\n"
        "4. Conclude with clear, actionable insights.\n"
        "Be precise and structure your response with headings."
    )


if __name__ == "__main__":
    mcp.run()
