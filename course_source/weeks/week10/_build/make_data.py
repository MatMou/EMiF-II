"""Build week10_data.xlsx. Run from the week10 folder: python _build/make_data.py"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

NAMES = {"Banks": "Banking", "Insur": "Insurance", "RlEst": "Real estate", "Fin": "Trading and investment firms",
         "Chips": "Electronic equipment", "Autos": "Automobiles", "Util": "Utilities", "Food": "Food products"}
ALL = """Agric Agriculture|Food Food products|Soda Candy and soda|Beer Beer and liquor|Smoke Tobacco products|Toys Recreation|Fun Entertainment|Books Printing and publishing|Hshld Consumer goods|Clths Apparel|Hlth Healthcare|MedEq Medical equipment|Drugs Pharmaceutical products|Chems Chemicals|Rubbr Rubber and plastic products|Txtls Textiles|BldMt Construction materials|Cnstr Construction|Steel Steel works|FabPr Fabricated products|Mach Machinery|ElcEq Electrical equipment|Autos Automobiles and trucks|Aero Aircraft|Ships Shipbuilding and railroad equipment|Guns Defence|Gold Precious metals|Mines Non-metallic and industrial metal mining|Coal Coal|Oil Petroleum and natural gas|Util Utilities|Telcm Communication|PerSv Personal services|BusSv Business services|Hardw Computers|Softw Computer software|Chips Electronic equipment|LabEq Measuring and control equipment|Paper Business supplies|Boxes Shipping containers|Trans Transportation|Whlsl Wholesale|Rtail Retail|Meals Restaurants, hotels, motels|Banks Banking|Insur Insurance|RlEst Real estate|Fin Trading and investment firms|Other Almost nothing (residual group)"""
ALL = dict(x.split(" ", 1) for x in ALL.split("|"))
raw = pd.read_csv("_build/raw/french_daily_49.csv", index_col="date")
raw.index = pd.to_datetime(raw.index.astype(str))
case = (raw / 100).round(6)
assert list(raw.columns[1:]) == list(ALL)
mes = case.loc["2018":, ["mkt", *NAMES]]
sheet = lambda d: d.rename_axis("date").reset_index()
write_workbook("week10_data.xlsx", sheets={"P3_mes": sheet(mes), "Case": sheet(case)}, readme={
    "title": "Week 10 data: market-based measures of systemic risk",
    "source": ("Real data. Kenneth R. French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html, files "
               "'Fama/French 3 Factors (Daily)' and '49 Industry Portfolios (Daily)' (value-weighted), retrieved 22 December 2026."),
    "notes": ("P3_mes: January 2018 to October 2026, used in Problems 3 and 4. Case: January 1990 to October 2026. "
              "The market includes all 49 industries. The files contain no debt data, so SRISK cannot be computed from them."),
    "variables": [("P3_mes", "date", "Trading day", "date"), ("P3_mes", "mkt", "Return of the US stock market", "decimal"),
                  *[("P3_mes", k, f"Return of the industry: {v}", "decimal") for k, v in NAMES.items()],
                  ("Case", "date", "Trading day", "date"), ("Case", "mkt", "Return of the US stock market", "decimal"),
                  *[("Case", k, f"Return of the industry: {v}", "decimal") for k, v in ALL.items()]]})
print(mes.shape, case.shape, "missing", int(case.isna().sum().sum()))
