"""The figures we ask about: SEC tags, wording for the question, and the label the report must show."""
import re

# key: (tags in order of preference, wording, regex for the row label, "flow" over a year or "stock" at a date)
CONCEPTS = {
    "revenue": (["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"], "total revenue", r"revenue|net sales|^sales", "flow"),
    "operating_income": (["OperatingIncomeLoss"], "operating income (loss)", r"operating (income|profit|loss|earnings|\(loss)|(income|loss|earnings|profit).{0,12} from operations", "flow"),
    "net_income": (["NetIncomeLoss"], "net income (loss) attributable to the company", r"net (income|loss|earnings|\(loss|\(income)", "flow"),
    "rnd": (["ResearchAndDevelopmentExpense"], "research and development expense", r"research|product development|technology and development|engineering", "flow"),
    "sga": (["SellingGeneralAndAdministrativeExpense"], "selling, general and administrative expense", r"selling|general and administrative|SG&A", "flow"),
    "tax": (["IncomeTaxExpenseBenefit"], "income tax expense (benefit)", r"income tax", "flow"),
    "cfo": (["NetCashProvidedByUsedInOperatingActivities"], "net cash provided by (used in) operating activities", r"operating activities|operations", "flow"),
    "capex": (["PaymentsToAcquirePropertyPlantAndEquipment"], "cash paid for property, plant and equipment", r"propert|capital expenditure|equipment|capital spending", "flow"),
    "buybacks": (["PaymentsForRepurchaseOfCommonStock"], "cash paid to repurchase common stock", r"repurchase|treasury|buyback|purchase.{0,20}(stock|shares)", "flow"),
    "dividends": (["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"], "cash dividends paid", r"dividend", "flow"),
    "assets": (["Assets"], "total assets", r"total assets|^assets", "stock"),
    "current_assets": (["AssetsCurrent"], "total current assets", r"total current assets", "stock"),
    "current_liabilities": (["LiabilitiesCurrent"], "total current liabilities", r"total current liabilities", "stock"),
    "equity": (["StockholdersEquity"], "stockholders' equity attributable to the company", r"equity|deficit", "stock"),
    "cash": (["CashAndCashEquivalentsAtCarryingValue"], "cash and cash equivalents", r"cash", "stock"),
    "inventory": (["InventoryNet"], "inventories", r"inventor", "stock"),
    "goodwill": (["Goodwill"], "goodwill", r"goodwill", "stock"),
}
RATIOS = {
    "net_margin": ("net_income", "revenue", "net profit margin (net income attributable to the company divided by total revenue)", "%"),
    "operating_margin": ("operating_income", "revenue", "operating margin (operating income divided by total revenue)", "%"),
    "current_ratio": ("current_assets", "current_liabilities", "current ratio (total current assets divided by total current liabilities)", "x"),
    "rnd_intensity": ("rnd", "revenue", "research and development expense as a percentage of total revenue", "%"),
    "return_on_assets": ("net_income", "assets", "return on assets (net income attributable to the company divided by year-end total assets)", "%"),
    "cash_conversion": ("cfo", "net_income", "ratio of operating cash flow to net income attributable to the company", "x"),
    "goodwill_share": ("goodwill", "assets", "goodwill as a percentage of total assets", "%"),
}
NUM = re.compile(r"\(?\$?\s?\(?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\)?")


def row_numbers(row):
    return [float(a.replace(",", "") + b) for a, b in NUM.findall(row)]


def shows(row, value):
    """Does this row print the value, in dollars, thousands, millions or billions?"""
    for m in NUM.finditer(row):
        x, dec = float(m[1].replace(",", "") + (m[2] or "")), len(m[2] or ".") - 1
        for scale in (1, 1e3, 1e6, 1e9):
            if scale == 1e9 and dec < 2:
                continue
            if x and abs(abs(value) / scale - x) <= 0.5 * 10**-dec + 1e-9 and abs(value) / scale >= 10:
                return True
    return False
