import os
from datetime import datetime
from zoneinfo import ZoneInfo
from fpdf import FPDF

IST = ZoneInfo("Asia/Kolkata")

PDF_DIR = "reports/pdfs"
os.makedirs(PDF_DIR, exist_ok=True)


def generate_stock_pdf(stock: dict) -> str:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    page_width = pdf.w - 2 * pdf.l_margin

    # ---------- Title ----------
    pdf.set_font("Arial", "B", 14)
    pdf.cell(page_width, 10, "Stock Analysis Report", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", size=10)

    # ---------- Safe Row Helper ----------
    def safe_get(key, default):
        val = stock.get(key)
        return default if val is None else val

    def row(label: str, value):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Arial", "B", 10)
        pdf.cell(45, 8, f"{label}:", ln=0)
        pdf.set_font("Arial", size=10)
        pdf.multi_cell(page_width - 45, 8, str(value))
        pdf.ln(1)

    # ---------- Core Info ----------
    row("Symbol", safe_get("symbol", "-"))
    row("Priority", safe_get("priority", "MEDIUM"))
    row("Action", safe_get("action", "HOLD"))
    row("Confidence", safe_get("confidence", "MEDIUM"))
    row("News Sentiment", safe_get("news_sentiment_label", "Neutral"))
    row("Sentiment Score", f"{float(safe_get('news_sentiment_score', 0.0)):.2f}")

    pdf.ln(2)

    # ---------- Price & Technicals ----------
    row("Current Price", safe_get("current_price", 0))
    row("Previous Close", safe_get("previous_close", 0))
    row("Predicted Price", safe_get("predicted_price", 0))
    row("RSI", safe_get("rsi", 0))
    row("MACD", safe_get("macd", 0))
    row("Support", safe_get("support", 0))
    row("Resistance", safe_get("resistance", 0))
    row("Pattern", safe_get("pattern", "-"))

    pdf.ln(2)

    # ---------- Probabilities ----------
    ml_prob = safe_get("ml_probability", 0)
    if isinstance(ml_prob, (int, float)):
        ml_prob_str = f"{int(ml_prob)}%" if ml_prob > 1 else f"{int(ml_prob * 100)}%"
    else:
        ml_prob_str = "-"

    trend_prob = safe_get("trend_probability", 0)
    if isinstance(trend_prob, (int, float)):
        trend_prob_str = f"{int(trend_prob)}%" if trend_prob > 1 else f"{int(trend_prob * 100)}%"
    else:
        trend_prob_str = "-"

    row("ML Probability", ml_prob_str)
    row("Trend Probability", trend_prob_str)
    row("Risk", safe_get("risk", "Low" if safe_get("confidence", "") == "HIGH" else "High"))

    pdf.ln(3)

    # ---------- Reasons ----------
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Arial", "B", 11)
    pdf.cell(page_width, 8, "Reasons:", ln=True)
    pdf.ln(1)

    pdf.set_font("Arial", size=10)

    reasons = stock.get("reasons", [])
    if not reasons:
        reasons = ["No strong signals identified"]

    for r in reasons:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(page_width, 7, f"- {r}")
        pdf.ln(1)

    # ---------- Timestamp ----------
    timestamp = stock.get(
        "timestamp",
        datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
    )

    pdf.ln(2)
    row("Generated At", timestamp)

    # ---------- Save ----------
    symbol = stock.get("symbol", "STOCK")
    filename = f"{symbol}_report.pdf"
    path = os.path.join(PDF_DIR, filename)

    pdf.output(path)

    print(f"📄 PDF generated successfully: {path}")
    return path
