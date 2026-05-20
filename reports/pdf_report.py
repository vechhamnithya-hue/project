import os
from fpdf import FPDF


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "pdfs")

os.makedirs(PDF_DIR, exist_ok=True)


class ReportPDF(FPDF):
    def header(self):
        self.set_font("Arial", "B", 14)
        self.cell(0, 10, "AI Stock Analysis Report", ln=True, align="C")
        self.ln(5)


def safe_text(value):
    """
    Converts any value to a safe printable string
    """
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    if isinstance(value, dict):
        return str(value)
    return str(value)


def generate_pdf(result: dict):
    filename = f"{result['symbol']}_report.pdf"
    filepath = os.path.join(PDF_DIR, filename)

    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", size=11)

    page_width = pdf.w - 2 * pdf.l_margin

    for key, value in result.items():
        text = f"{key}: {safe_text(value)}"
        pdf.multi_cell(page_width, 8, text)
        pdf.ln(1)

    pdf.output(filepath)
    return filepath
