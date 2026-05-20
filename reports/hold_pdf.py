from fpdf import FPDF
from datetime import datetime
from zoneinfo import ZoneInfo
import os

IST = ZoneInfo("Asia/Kolkata")

OUTPUT_DIR = "reports/pdfs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_hold_pdf(hold_results: list) -> str:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, "Stock Analysis Report", ln=True)
    pdf.ln(2)

    pdf.set_font("Arial", size=11)
    pdf.cell(0, 8, "Action : HOLD", ln=True)
    pdf.cell(0, 8, "Confidence : HOLD", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Stocks:", ln=True)
    pdf.ln(2)

    pdf.set_font("Arial", size=10)

    usable_width = pdf.w - pdf.l_margin - pdf.r_margin  # ✅ SAFE WIDTH

    for stock in hold_results:
        symbol = stock.get("symbol", "N/A")
        ml = round(float(stock.get("ml_prob", 0.0)) * 100, 1)
        risk = stock.get("risk", "nan")

        line = f"- {symbol} | ML {ml}% | Risk {risk}"
        pdf.multi_cell(usable_width, 7, line)

    pdf.ln(4)
    pdf.set_font("Arial", size=9)
    pdf.cell(
        0,
        8,
        f"Generated At: {datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')}",
        ln=True,
    )

    filename = f"HOLD_SUMMARY_{datetime.now(IST).strftime('%Y%m%d_%H%M%S')}.pdf"
    path = os.path.join(OUTPUT_DIR, filename)

    pdf.output(path)

    print(f"📄 HOLD PDF generated: {path}")
    return path
