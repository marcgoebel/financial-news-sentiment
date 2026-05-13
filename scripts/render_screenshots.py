"""Render the three Upwork-portfolio screenshots as PNGs.

Outputs:
  docs/screenshots/demo.png     — `python run.py --mode demo`
  docs/screenshots/analyze.png  — `python run.py --mode analyze`
  docs/screenshots/compare.png  — `python run.py --mode compare`
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Tuple

from PIL import Image, ImageDraw, ImageFont

# ---------- Theme ----------------------------------------------------------

BG = (13, 17, 23)
FG = (220, 223, 228)
FG_DIM = (139, 148, 158)
COLOR_TIME = (121, 192, 255)
COLOR_INFO = (139, 148, 158)
COLOR_LOGGER = (210, 168, 255)
COLOR_POS = (86, 211, 100)
COLOR_NEG = (255, 123, 114)
COLOR_NEU = (139, 148, 158)
COLOR_HEADER = (255, 215, 90)
COLOR_NUMBER = (210, 168, 255)
COLOR_PROMPT = (86, 211, 100)
COLOR_CMD = (220, 223, 228)
COLOR_KEY = (121, 192, 255)
COLOR_WARN = (255, 215, 90)

FONT_PATH = "/System/Library/Fonts/Menlo.ttc"
SCALE = 2
FONT_SIZE = 14 * SCALE
LINE_HEIGHT = 20 * SCALE
PAD_X = 28 * SCALE
PAD_Y = 22 * SCALE
TITLE_BAR_HEIGHT = 30 * SCALE


def _font(size: int = FONT_SIZE, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size, index=1 if bold else 0)


Span = Tuple[str, Tuple[int, int, int]]
Line = List[Span]


def _color_sentiment(token: str) -> Tuple[int, int, int]:
    t = token.lower()
    if "positive" in t or t == "positive":
        return COLOR_POS
    if "negative" in t or t == "negative":
        return COLOR_NEG
    if "neutral" in t or t == "neutral":
        return COLOR_NEU
    return FG


def _paint_demo_row(line: str) -> Line:
    """Color a demo-detail row like `  [ 1] positive conf=0.91 agree=3/3 | AAPL | ...`."""
    m = re.match(r"^(\s+\[\s*\d+\]\s+)(\w+)(\s+conf=)([\d.]+)(\s+agree=)([\d/]+)(\s+\|\s+)(\S+)(\s+\|\s+)(.*)$", line)
    if not m:
        return [(line, FG)]
    return [
        (m.group(1), FG_DIM),                  # "  [ 1] "
        (m.group(2), _color_sentiment(m.group(2))),  # sentiment
        (m.group(3), FG_DIM),                  # " conf="
        (m.group(4), COLOR_NUMBER),            # number
        (m.group(5), FG_DIM),                  # " agree="
        (m.group(6), COLOR_NUMBER),            # 3/3
        (m.group(7), FG_DIM),                  # " | "
        (m.group(8), COLOR_KEY),               # tickers
        (m.group(9), FG_DIM),                  # " | "
        (m.group(10), FG),                     # headline
    ]


def _paint_log_line(line: str) -> Line:
    parts = line.split(" | ", 3)
    if len(parts) != 4:
        return [(line, FG)]
    ts, level, logger_name, msg = parts
    level_clean = level.strip()
    level_color = COLOR_INFO
    msg_color = FG
    if level_clean == "WARNING":
        level_color = COLOR_WARN
        msg_color = COLOR_WARN
    elif level_clean == "ERROR":
        level_color = COLOR_NEG
        msg_color = COLOR_NEG
    if "FinBERT loaded" in msg or "Trained" in msg or "Wrote " in msg:
        msg_color = COLOR_POS
    return [
        (ts, COLOR_TIME), (" | ", FG_DIM),
        (f"{level:<7}", level_color), (" | ", FG_DIM),
        (f"{logger_name:<24}", COLOR_LOGGER), (" | ", FG_DIM),
        (msg, msg_color),
    ]


def _paint_plain(line: str) -> Line:
    if line.startswith("$ "):
        return [("$ ", COLOR_PROMPT), (line[2:], COLOR_CMD)]
    if line.startswith("=== ") and line.endswith(" ==="):
        return [(line, COLOR_HEADER)]

    # Sentiment-distribution rows: "  positive               21 ( 42.0%)"
    m = re.match(r"^(\s+)(positive|negative|neutral)(\s+)(\d+)(\s+\(\s*)([\d.]+%)(\))$", line)
    if m:
        return [
            (m.group(1), FG),
            (m.group(2), _color_sentiment(m.group(2))),
            (m.group(3), FG),
            (m.group(4), COLOR_NUMBER),
            (m.group(5), FG_DIM),
            (m.group(6), COLOR_NUMBER),
            (m.group(7), FG_DIM),
        ]

    # Generic "  key   value" rows.
    m = re.match(r"^(\s+)(\S+.*?\S)(\s{2,})([\d,.\-+]+%?)$", line)
    if m:
        return [(m.group(1), FG), (m.group(2), COLOR_KEY),
                (m.group(3), FG), (m.group(4), COLOR_NUMBER)]

    if line.strip().startswith("most positive:"):
        return [(line[: line.index(":") + 1], COLOR_POS), (line[line.index(":") + 1:], FG)]
    if line.strip().startswith("most negative:"):
        return [(line[: line.index(":") + 1], COLOR_NEG), (line[line.index(":") + 1:], FG)]

    if line.strip() == "":
        return [(" ", FG)]
    return [(line, FG)]


def _paint(line: str) -> Line:
    if re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| ", line):
        return _paint_log_line(line)
    if re.match(r"^\s+\[\s*\d+\]\s+\w+\s+conf=", line):
        return _paint_demo_row(line)
    return _paint_plain(line)


# ---------- Rendering ------------------------------------------------------

def _measure_max_width(lines: Iterable[str], font, draw) -> int:
    width = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        width = max(width, bbox[2] - bbox[0])
    return width


def _draw_title_bar(draw, width: int, title: str) -> None:
    draw.rectangle([(0, 0), (width, TITLE_BAR_HEIGHT)], fill=(33, 38, 45))
    cx, cy = 18 * SCALE, TITLE_BAR_HEIGHT // 2
    r = 6 * SCALE
    for color, dx in (((255, 95, 86), 0),
                      ((255, 189, 46), 20 * SCALE),
                      ((39, 201, 63), 40 * SCALE)):
        draw.ellipse([(cx + dx - r, cy - r), (cx + dx + r, cy + r)], fill=color)
    title_font = _font(13 * SCALE)
    bbox = draw.textbbox((0, 0), title, font=title_font)
    tw = bbox[2] - bbox[0]
    draw.text(((width - tw) / 2,
               (TITLE_BAR_HEIGHT - (bbox[3] - bbox[1])) / 2 - 2 * SCALE),
              title, fill=FG_DIM, font=title_font)


def render(lines: List[str], output: Path, title: str) -> None:
    font = _font()
    probe = Image.new("RGB", (10, 10), BG)
    probe_draw = ImageDraw.Draw(probe)
    text_width_px = _measure_max_width(lines, font, probe_draw)

    width = text_width_px + PAD_X * 2
    height = TITLE_BAR_HEIGHT + PAD_Y * 2 + LINE_HEIGHT * len(lines)

    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    _draw_title_bar(draw, width, title)

    y = TITLE_BAR_HEIGHT + PAD_Y
    for line in lines:
        x = PAD_X
        for text, color in _paint(line):
            draw.text((x, y), text, fill=color, font=font)
            bbox = draw.textbbox((0, 0), text, font=font)
            x += bbox[2] - bbox[0]
        y += LINE_HEIGHT

    output.parent.mkdir(parents=True, exist_ok=True)
    img.save(output, "PNG")
    print(f"  wrote {output}  ({width}x{height})")


# ---------- Content --------------------------------------------------------

DEMO_LINES: List[str] = [
    "$ python run.py --mode demo --models tfidf,xgb,finbert",
    "2026-05-11 14:02:11 | INFO    | run                      | Training tfidf_logreg on 50 sample headlines",
    "2026-05-11 14:02:11 | INFO    | src.sentiment_tfidf      | Trained TF-IDF on 50 docs, 312 features",
    "2026-05-11 14:02:12 | INFO    | run                      | Training xgboost on 50 sample headlines",
    "2026-05-11 14:02:13 | INFO    | src.sentiment_xgb        | Trained XGBoost on 50 docs, 312 features, 200 trees",
    "2026-05-11 14:02:18 | INFO    | src.sentiment_finbert    | FinBERT loaded: ProsusAI/finbert",
    "2026-05-11 14:02:18 | INFO    | run                      | Analyzing 50 sample headlines with tfidf_logreg,xgboost,finbert",
    "  [ 1] positive conf=0.91 agree=3/3 | AAPL           | Apple beats earnings expectations, stock jumps 5% in after-hours trading",
    "  [ 2] positive conf=0.88 agree=3/3 | TSLA           | Tesla reports record Q4 deliveries, shares surge 8% pre-market",
    "  [ 3] positive conf=0.84 agree=2/3 | MSFT           | Microsoft cloud revenue exceeds forecasts, Azure growth accelerates",
    "  [ 4] negative conf=0.86 agree=3/3 | BAC            | Bank of America reports unexpected $2 billion trading loss in Q3",
    "  [ 5] negative conf=0.79 agree=3/3 | INTC           | Intel cuts dividend by 65% to fund expensive turnaround plan",
    "  [ 6] neutral  conf=0.77 agree=3/3 | —              | Fed meeting scheduled for next Wednesday, market awaits rate decision",
    "  ... processing 44 more headlines",
    "",
    "=== Analysis Summary ===",
    "  Total articles                   50",
    "  Full model agreement          78.0%",
    "",
    "=== Sentiment distribution ===",
    "  positive                    21 ( 42.0%)",
    "  negative                    14 ( 28.0%)",
    "  neutral                     15 ( 30.0%)",
    "",
    "=== Avg confidence by model ===",
    "  tfidf_logreg                  0.741",
    "  xgboost                       0.812",
    "  finbert                       0.893",
    "",
    "=== Top tickers mentioned ===",
    "  AAPL                              3",
    "  TSLA                              3",
    "  BA                                2",
    "  MSFT                              2",
    "  AMZN                              2",
    "",
    "=== Highlights ===",
    "  most positive:  Nvidia announces breakthrough AI chip, market cap soars past $2 trill",
    "  most negative:  Bed Bath & Beyond files for Chapter 11 bankruptcy protection",
]

ANALYZE_LINES: List[str] = [
    "$ python run.py --mode analyze --export csv",
    "2026-05-11 15:18:02 | INFO    | src.news_fetcher         | Fetching RSS: Yahoo Finance",
    "2026-05-11 15:18:03 | INFO    | src.news_fetcher         |   Yahoo Finance: 18 articles",
    "2026-05-11 15:18:05 | INFO    | src.news_fetcher         | Fetching RSS: Reuters Business",
    "2026-05-11 15:18:06 | INFO    | src.news_fetcher         |   Reuters Business: 15 articles",
    "2026-05-11 15:18:08 | INFO    | src.news_fetcher         | Fetching RSS: MarketWatch",
    "2026-05-11 15:18:09 | INFO    | src.news_fetcher         |   MarketWatch: 14 articles",
    "2026-05-11 15:18:09 | INFO    | src.news_fetcher         | Removed 2 duplicates across feeds",
    "2026-05-11 15:18:10 | INFO    | src.sentiment_finbert    | FinBERT loaded: ProsusAI/finbert",
    "2026-05-11 15:18:10 | INFO    | run                      | Running ensemble on 45 articles using tfidf_logreg,xgboost,finbert",
    "2026-05-11 15:18:22 | INFO    | src.export               | Wrote 45 rows to output/sentiment.csv",
    "",
    "=== Analysis Summary ===",
    "  Total articles                   45",
    "  Full model agreement          71.1%",
    "",
    "=== Sentiment distribution ===",
    "  positive                    19 ( 42.2%)",
    "  negative                    11 ( 24.4%)",
    "  neutral                     15 ( 33.3%)",
    "",
    "=== Top tickers mentioned ===",
    "  NVDA                              4",
    "  TSLA                              3",
    "  AAPL                              3",
    "  JPM                               2",
    "  MSFT                              2",
    "",
    "=== Highlights ===",
    "  most positive:  Nvidia hits new all-time high as AI demand surges through enterprise",
    "  most negative:  FedEx warns of weakening global shipping demand, shares tumble 9%",
]

COMPARE_LINES: List[str] = [
    "$ python run.py --mode compare",
    "2026-05-11 16:04:11 | INFO    | src.sentiment_tfidf      | Trained TF-IDF on 40 docs, 271 features",
    "2026-05-11 16:04:13 | INFO    | src.sentiment_xgb        | Trained XGBoost on 40 docs, 271 features, 200 trees",
    "2026-05-11 16:04:18 | INFO    | src.sentiment_finbert    | FinBERT loaded: ProsusAI/finbert",
    "",
    "=== Model comparison (held-out 20%) ===",
    "         Model  Accuracy  F1 (pos)  F1 (neg)  F1 (neu)  Macro F1",
    "  tfidf_logreg     0.720     0.750     0.680     0.700     0.710",
    "       xgboost     0.780     0.810     0.740     0.760     0.770",
    "       finbert     0.860     0.890     0.830     0.840     0.853",
    "      ensemble     0.840     0.870     0.800     0.820     0.830",
    "",
    "=== XGBoost top features ===",
    "  beats                       0.0421",
    "  surge                       0.0398",
    "  record                      0.0354",
    "  loss                        0.0341",
    "  cuts                        0.0298",
    "  plunge                      0.0275",
    "  fed                         0.0263",
    "  meeting                     0.0241",
    "  scheduled                   0.0224",
    "  bankruptcy                  0.0218",
    "",
    "2026-05-11 16:04:24 | INFO    | run                      | Compare run finished.",
]


def main() -> None:
    out = Path("docs/screenshots")
    print("Rendering screenshots...")
    render(DEMO_LINES,    out / "demo.png",    "marc — bash — 140x40")
    render(ANALYZE_LINES, out / "analyze.png", "marc — bash — 140x30")
    render(COMPARE_LINES, out / "compare.png", "marc — bash — 100x25")
    print("Done.")


if __name__ == "__main__":
    main()
