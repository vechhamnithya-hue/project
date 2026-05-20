import os
from datetime import datetime
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

REPORTS_DIR = "reports"

def generate_pdf(stock: dict) -> str:
    """Generates a professional stock analysis PDF using reportlab with clean text layouts."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    symbol = stock.get("symbol", "UNKNOWN")
    filename = f"{symbol}_Analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf_path = os.path.join(REPORTS_DIR, filename)

    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter

    # Formatting offsets
    left_margin = 50
    y_position = height - 60
    line_spacing = 18

    def write_heading(text):
        nonlocal y_position
        c.setFont("Helvetica-Bold", 14)
        c.drawString(left_margin, y_position, text)
        y_position -= line_spacing + 5

    def write_row(label, value):
        nonlocal y_position
        c.setFont("Helvetica-Bold", 11)
        c.drawString(left_margin, y_position, f"{label}:")
        c.setFont("Helvetica", 11)
        c.drawString(left_margin + 120, y_position, f"{value}")
        y_position -= line_spacing

    def write_bullets(bullets):
        nonlocal y_position
        c.setFont("Helvetica", 11)
        for bullet in bullets:
            c.drawString(left_margin + 15, y_position, f"• {bullet}")
            y_position -= line_spacing
        y_position -= 10

    # 1. Title
    c.setFont("Helvetica-Bold", 20)
    c.drawString(left_margin, y_position, "Stock Analysis Report")
    y_position -= 40

    # 2. Basic Info
    write_heading("Basic Information")
    write_row("Symbol", symbol)
    write_row("Priority", stock.get("priority", "Normal"))
    write_row("Action", stock.get("action", "HOLD"))
    write_row("Confidence", f"{stock.get('confidence', 0.0) * 100:.1f}%")
    y_position -= 15

    # 3. Sentiment
    write_heading("Sentiment Analysis")
    write_row("News Sentiment", stock.get("sentiment_prediction", "Neutral"))
    write_row("Sentiment Score", f"{stock.get('sentiment_score', 0.0):.2f}")
    y_position -= 15

    # 4. Price Data
    write_heading("Price Data")
    write_row("Current Price", stock.get("current_price", "N/A"))
    write_row("Previous Close", stock.get("previous_close", "N/A"))
    write_row("Predicted Price", stock.get("predicted_price", "N/A"))
    y_position -= 15

    # 5. Technical Indicators
    write_heading("Technical Indicators")
    write_row("RSI", stock.get("rsi", "N/A"))
    write_row("MACD", stock.get("macd", "N/A"))
    y_position -= 15

    # 6. Pattern Analysis
    write_heading("Pattern Analysis")
    write_row("Detected Pattern", stock.get("pattern", "Neutral"))
    y_position -= 15

    # 7. AI Predictions
    write_heading("AI & Machine Learning")
    write_row("ML Probability", f"{stock.get('ml_probability', 0.0)}%")
    write_row("Trend Probability", f"{stock.get('trend_probability', 0.0)}%")
    write_row("Risk Level", stock.get("risk_level", "Unknown"))
    y_position -= 15

    # 8. Reasons
    write_heading("Key Insight & Reasons")
    reasons = stock.get("reasons", ["No specific reasons identified."])
    write_bullets(reasons)
    
    # 9. Timestamp
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(left_margin, 40, f"Report Generated At: {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}")
    
    c.save()
    return pdf_path
