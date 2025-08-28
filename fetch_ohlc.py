from fetch_ohlc_crypto import save_crypto_data
from fetch_ohlc_stock import save_stock_data

if __name__ == "__main__":
    symbol_stocks = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]
    save_stock_data(symbol_stocks, start_date="2024-01-01", end_date="2024-12-31")

    symbols_crypto = ["BTC/USD", "ETH/USD", "SOL/USD", "AVAX/USD", "DOGE/USD"]
    save_crypto_data(symbols_crypto, start_date="2024-01-01", end_date="2024-12-31")
