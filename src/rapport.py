"""Rapport PDF des prédictions."""
from datetime import date

from fpdf import FPDF

def creer_pdf(resultats):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "BreastCare AI - Rapport d'analyse", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    malins = int((resultats["Prédiction"] == "Maligne").sum())
    pdf.multi_cell(0, 6, f"Date : {date.today():%d/%m/%Y}\nCas analysés : {len(resultats)} - prédits malins : {malins}\n"
                         "Projet académique : ne remplace pas un diagnostic médical.",
                   new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    with pdf.table(text_align="CENTER") as table:
        table.row(["Cas", "Prédiction", "Probabilité maligne (%)"])
        for n, (pred, proba) in enumerate(resultats.itertuples(index=False), 1):
            table.row([str(n), pred, f"{proba:.1f}"])
    return bytes(pdf.output())
