# Market Intel

**Indian Stock Intelligence & One-Day Market Direction Research**

Market Intel is an educational Streamlit application for exploring NSE-listed equities using historical market data, technical indicators, machine learning, and historical backtesting.

It investigates whether information available at the end of a trading session can help classify the direction of the next session's close-to-close return. It is a research prototype—not an automated trading system, investment recommendation, or financial-advice service.

## Features

- Historical OHLCV data for selected NSE-listed stocks, retrieved through Yahoo Finance
- Interactive price overview and technical-indicator dashboard
- One-trading-day positive-return classification
- Comparison of Logistic Regression, Random Forest, Gradient Boosting, and HistGradientBoosting
- Compact and full feature-set evaluation
- Chronological train/validation/test evaluation with validation-based model and threshold selection
- Expanding-window walk-forward evaluation
- Transaction-cost-aware backtesting against Buy & Hold and Momentum baselines
- Transparent reliability checks with moderately relaxed BUY/SELL eligibility rules

## Project structure

```text
Market_Intel/
├── app.py                      # Streamlit application and dashboard
├── market_intel/
│   ├── __init__.py
│   ├── signals.py               # BUY/SELL decision rules and reliability checks
│   ├── data_loader.py           # Historical market data retrieval
│   ├── technical_analysis.py    # Technical indicators and features
│   ├── ml_pipeline.py           # Dataset construction and model evaluation
│   ├── evaluation.py            # Holdout metrics and feature importance
│   └── backtesting.py           # Strategy simulation and performance metrics
├── tests/
│   └── test_signals.py           # Unit tests for signal and reliability rules
├── requirements.txt             # Python dependencies
├── runtime.txt                  # Hosted runtime configuration
├── .gitignore
├── LICENSE
└── README.md
```

## Setup

Python 3.11 is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/Chitesh-Jindal/Market_Intel.git
cd Market_Intel
```

### 2. Create and activate a virtual environment

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\\Scripts\\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
python -m streamlit run app.py
```

Choose a stock and historical period in the sidebar, then select **Run Market Intel**.

## Methodology

### Prediction target

For each completed session (t), the target is whether the next session's close-to-close return is positive:

```text
Next_Day_Return(t) = Close(t+1) / Close(t) - 1
Target(t) = 1 if Next_Day_Return(t) > 0, otherwise 0
```

Features are calculated using information available through the current session's close. Forward returns and future prices are not included in the model feature matrix.

### Evaluation

- Data is divided chronologically; it is not randomly shuffled.
- Model and probability-threshold selection use validation data.
- The final holdout is kept separate from model selection.
- Expanding-window walk-forward folds test performance across multiple later periods.
- Results are compared with majority-class baselines.

### Signal decisions and reliability checks

The dashboard keeps a neutral HOLD zone rather than treating every model classification as a trade. The BUY probability floor is 55% and the SELL / AVOID ceiling is 45%; the validation-selected classification threshold can make either boundary stricter. A BUY requires a probability at or above the higher of 55% and the selected threshold. A SELL / AVOID requires a probability at or below the lower of 45% and the selected threshold.

Before displaying BUY or SELL / AVOID, the app applies a historical screening gate:

- Holdout accuracy may be no more than 1 percentage point below the training-majority baseline.
- Mean walk-forward accuracy may be no more than 1 percentage point below its mean fold baseline.
- Mean walk-forward balanced accuracy must be at least 0.51.
- Mean walk-forward ROC-AUC must be at least 0.51.
- At least half of the valid walk-forward folds, with a minimum of two, must beat their own majority baseline.

The app displays each check as PASS or FAIL. These are screening guardrails, not a statistical significance test or a guarantee of profitability. Probabilities are not guaranteed to be calibrated.

For presentations, an optional **Presentation Demo Mode** is available in the sidebar. It displays a demo BUY direction when the latest model probability is at least 50%, and a demo SELL direction otherwise. This bypasses the historical reliability gate for the displayed label only. The mode is visibly marked as demo-only and does not change model training, evaluation results, or backtesting. It must not be presented as a validated trading recommendation.

### Backtesting

Because a signal is available only after the current session closes, simulated positions enter at the next session's open and exit at that session's close. Transaction costs are included. The ML backtest uses the same BUY and SELL probability boundaries displayed in the dashboard. Results are compared with Buy & Hold and Momentum strategies.

The classification target (close-to-close) and simulated trade return (next-open-to-close) are related but not identical measurements.

## Limitations and responsible use

Daily stock returns are noisy, market relationships change over time, and historical performance does not guarantee future results. Model probabilities are not guaranteed to be calibrated. Backtests depend on data quality and execution assumptions, and Yahoo Finance availability may change.

Market Intel is intended for academic demonstration and experimentation. It does not connect to brokers, place orders, or manage a portfolio. Nothing in the application should be treated as financial advice.

## License

See [LICENSE](LICENSE).
