from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).with_name('daily_sales.csv')


def load_daily_sales():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f'Preprocessed sales file not found: {DATA_PATH}')

    daily = pd.read_csv(DATA_PATH, parse_dates=['date'])
    daily = daily.sort_values('date').set_index('date')
    return daily['total_sales']


def create_forecast_plot(series, forecast_dates, forecast_values, title, output_path, model_label='Forecast'):
    plt.figure(figsize=(12, 5))
    plt.plot(series.index, series.values, label='Actual sales', color='royalblue', linewidth=1.8)
    plt.plot(forecast_dates, forecast_values, label=model_label, color='tomato', linewidth=1.8, linestyle='--')
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Total Sales ($)')
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
