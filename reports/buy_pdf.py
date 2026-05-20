from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from datetime import datetime
from zoneinfo import ZoneInfo
import os

IST = ZoneInfo("Asia/Kolkata")


def generate_buy_pdf(stock):
    os.makedirs("reports/pdfs", exist_ok=True)
    ts = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    path = f"reports/pdfs/{stock['symbol']}_{stock['action']}_{ts}.pdf"

    c = canvas.Canvas(path, pagesize=A4)
    y = 800

    def line(text):
        nonlocal y
        c.drawString(50, y, text)
        y -= 18

    line("AI Stock Analysis – Detailed Report")
    line("----------------------------------")

    line(f"Symbol          : {stock['symbol']}")
    line(f"Priority        : {stock['priority']}")
    line(f"Action          : {stock['action']}")
    line(f"Confidence      : {stock['confidence']}")
    line(f"News Sentiment  : {stock['news_sentiment']}")
    line("")

    line("Price Details")
    line("-------------")
    line(f"Current Close   : {stock['current_close']}")
    line(f"Previous Close  : {stock['previous_close']}")
    line(f"Average Price   : {stock['avg_price']}")
    line(f"Expected Price  : {stock['expected_price']}")
    line("")

    line("Technical Indicators")
    line("--------------------")
    line(f"RSI             : {stock['rsi']}")
    line(f"MACD            : {stock['macd']}")
    line(f"Support         : {stock['support']}")
    line(f"Resistance      : {stock['resistance']}")
    line(f"Volume Status   : {stock['volume']}")
    line(f"Pattern         : {stock['pattern']}")
    line("")

    line("AI Probabilities")
    line("----------------")
    line(f"ML Probability      : {round(stock['ml_prob'] * 100,1)}%")
    line(f"Trend Probability  : {round(stock['trend_prob'] * 100,1)}%")
    line(f"Risk Score         : {round(stock['risk'],3)}")
    line("")

    line("Reasons")
    line("-------")
    for r in stock["reasons"]:
        line(f"- {r}")

    line("")
    line(f"Generated At (IST): {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')}")

    c.save()
    return path
