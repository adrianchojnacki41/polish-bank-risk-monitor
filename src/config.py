from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"
NBP_URL = "https://api.nbp.pl/api/exchangerates/rates/a/"
HEADERS = {"User-Agent": "Mozilla/5.0"}
POWERBI_DIR = PROCESSED_DIR / "powerbi"

START_DATE = "2015-01-01"
TRADING_DAYS = 252
STOCK_COLUMNS = ["date", "ticker", "currency", "open", "high", "low", "close", "adjclose", "volume"]

TICKERS = {
    "PKO BP": "PKO.WA",
    "Pekao": "PEO.WA",
    "mBank": "MBK.WA",
    "ING": "ING.WA",
    "Millennium": "MIL.WA",
    "Alior": "ALR.WA",
}

CURRENCIES = ["EUR", "CHF", "USD"]