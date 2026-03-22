# Financial Market Prediction System

This project is a predictive system that builds machine learning models (Random Forest and Logistic Regression) to estimate stock movement (Up or Down) using historical market data.

## Features
- **Data Collection**: Retrieves historical stock pricing from Yahoo Finance using `yfinance`.
- **Feature Engineering**: Calculates technical indicators like Moving Averages (SMA, EMA) and Volatility (Bollinger Bands, Rolling Standard Deviation).
- **Modeling**: Uses Logistic Regression and Random Forest Classifiers.
- **Evaluation**: Employs Time Series Cross-Validation to evaluate model performance without look-ahead bias.

## Setup Instructions

1. **Clone the repository** (if applicable) and navigate to the project directory:
   ```bash
   cd "Financial Market Prediction System"
   ```

2. **Create a virtual environment (Recommended)**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

To run the full pipeline, execute `src/main.py`. You can specify a stock ticker using the `--ticker` argument (defaults to 'AAPL').

```bash
python src/main.py --ticker MSFT
```
