import os
import smtplib
from datetime import datetime
from zoneinfo import ZoneInfo
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication

from api.report_generator import generate_pdf

IST = ZoneInfo("Asia/Kolkata")

EMAIL_ID = os.getenv("EMAIL_ID", "nvechham@gmail.com")
EMAIL_APP_PASSWORD = os.getenv("EMAIL_APP_PASSWORD", "jtgnabcnmgvkfpxc")

def send_stock_email(stock: dict):
    # ---------- PDF Generation ----------
    # Generate the PDF report first so we can attach it
    pdf_path = None
    try:
        pdf_path = generate_pdf(stock)
        stock["pdf_path"] = pdf_path # Inject back if needed
    except Exception as e:
        print(f"⚠️ PDF Generation failed for {stock.get('symbol', 'UNKNOWN')}: {e}")

    # ---------- Safety ----------
    if not EMAIL_ID or not EMAIL_APP_PASSWORD:
        print("⚠️ Email credentials not set. Skipping email.")
        return

    symbol = stock.get("symbol", "UNKNOWN")
    action = stock.get("final_prediction", stock.get("action", "HOLD"))
    confidence = stock.get("confidence", 0.0) * 100
    sentiment_label = stock.get("sentiment_prediction", stock.get("news_sentiment_label", "Neutral"))
    sentiment_score = stock.get("sentiment_score", stock.get("news_sentiment_score", 0.0))
    reasons = stock.get("reasons", ["No specific reasons identified."])
    timestamp = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    # ---------- Email Body Formatted Precisely ----------
    reasons_text = "\n".join(f"* {r}" for r in reasons)
    body = f"""{action} Alert | {symbol}

## Stock Analysis Report

Symbol      : {symbol}
Action      : {action}
Confidence  : {confidence:.1f}
Sentiment   : {sentiment_label} ({float(sentiment_score):.2f})

Reasons:

{reasons_text}

Generated At:
{timestamp}"""

    msg = MIMEMultipart()
    msg["From"] = EMAIL_ID
    msg["To"] = EMAIL_ID
    msg["Subject"] = f"{action} Alert | {symbol}"

    msg.attach(MIMEText(body, "plain"))

    # ---------- Attach PDF ----------
    if pdf_path and os.path.exists(pdf_path):
        with open(pdf_path, "rb") as f:
            pdf = MIMEApplication(f.read(), _subtype="pdf")
            pdf.add_header(
                "Content-Disposition",
                "attachment",
                filename=os.path.basename(pdf_path),
            )
            msg.attach(pdf)
    else:
        print(f"⚠️ PDF not attached for {symbol}")

    # ---------- Send ----------
    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(EMAIL_ID, EMAIL_APP_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"📧 Email sent for {symbol}")
    except Exception as e:
        print(f"❌ Email failed for {symbol}: {e}")
