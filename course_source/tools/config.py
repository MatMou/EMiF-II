"""Settings of the course. Edit this file, then run build_course.py and build_site.py."""

COURSE = "Empirical Methods in Finance II"
TAGLINE = "Changing Parameters, Joint Volatility and Systemic Risk"
AUTHOR = "Mathis Mourey"

# Shown in the headers of the PDFs. Leave empty to print the course name only.
COURSE_CODE = ""
ACADEMIC_YEAR = ""

# Policies of the syllabus. The section is left out as long as one of them is empty.
POLICIES = {"attendance": "", "late submission": "", "academic integrity": "", "use of language models": ""}

# GitHub repository (owner/name). Notebooks opened in Google Colab download their workbook from it.
# On GitHub Actions, the name of the repository that runs the workflow is used instead.
REPOSITORY = "MatMou/Empirical-Methods-in-Finance-II"
BRANCH = "main"

WEEKS = {
    1: "Unit Roots and Cointegration",
    2: "Vector Error-Correction Models",
    3: "Parameter Instability and Structural Breaks",
    4: "State-Space Models and the Kalman Filter",
    5: "Time-Varying Parameter Models I: Univariate",
    6: "Time-Varying Parameter Models II: Multivariate",
    7: "Multivariate Volatility I: VECH and BEKK",
    8: "Multivariate Volatility II: CCC and DCC",
    9: "Tail Risk",
    10: "Systemic Risk I: Market-Based Measures",
    11: "Systemic Risk II: Connectedness and Networks",
}

PARTS = [
    ("Long-run relations", [1, 2]),
    ("Time-varying parameters", [3, 4, 5, 6]),
    ("Multivariate volatility", [7, 8]),
    ("Tail and systemic risk", [9, 10, 11]),
]

BLURBS = {
    1: "Why two unrelated trends can look related, and how to test whether stock prices and dividends share one.",
    2: "How two series return to a common long-run relation, with short and long interest rates.",
    3: "Whether a coefficient has changed, when it changed, and what a constant estimate hides about bank betas.",
    4: "How to separate a signal from noise one observation at a time, with the trend in market volatility.",
    5: "A regression whose coefficients drift, applied to the beta of banks through several crises.",
    6: "A system whose coefficients and covariances both change, and the link between interest rates and stocks.",
    7: "How variances and covariances move together, and whether volatility spills over from banks to other industries.",
    8: "Correlations that change every day, and the periods in which bonds did and did not hedge stocks.",
    9: "Value at risk, expected shortfall and backtests, on 9,276 days that include 2008 and 2020.",
    10: "MES, SRISK and CoVaR: what each one conditions on, and why their rankings of banks disagree.",
    11: "Volatility shocks as a network of industries, and why a high index does not prove contagion.",
}

# Idea or tool of the week (used for the small charts).
SIGNS = {1: "trend", 2: "trend", 3: "break", 4: "filter", 5: "drift", 6: "drift", 7: "volatility", 8: "volatility", 9: "tail", 10: "tail", 11: "network"}

# Core readings: keys of plan/references.bib.
READINGS = {
    1: ["engle1987", "granger1974", "dickey1979", "tsay2010", "campbell1987"],
    2: ["johansen1991", "lutkepohl2005", "tsay2010", "campbell1987"],
    3: ["andrews1993", "bai1998", "hansen2000", "chow1960", "fama1997"],
    4: ["durbin2012", "kalman1960", "muth1960", "tsay2010"],
    5: ["durbin2012", "stock1998", "koop2013", "ferson1996"],
    6: ["primiceri2005", "koop2013", "kilian2017", "campbell2017", "baele2010"],
    7: ["englekroner1995", "bauwens2006", "bollerslev1988", "patton2011", "tsay2010"],
    8: ["engle2002", "bollerslev1990", "cappiello2006", "englecolacito2006", "campbell2017", "forbes2002"],
    9: ["artzner1999", "kupiec1995", "christoffersen1998", "koenker1978", "mcneil2000", "englemanganelli2004"],
    10: ["benoit2017", "acharya2017", "brownlees2016", "adrian2016", "danielsson2016", "loffler2018"],
    11: ["diebold2012", "diebold2014", "antonakakis2020", "billio2012", "demirer2018", "acemoglu2015"],
}
