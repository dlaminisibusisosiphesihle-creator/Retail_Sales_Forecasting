from pathlib import Path
import pandas as pd
from forecast_utils import load_daily_sales, create_forecast_plot

OUTPUT_PATH = Path(__file__).with_name('moving_average.png')
WINDOW = 7
HORIZON = 30


def build_moving_average_forecast(series, window=WINDOW, horizon=HORIZON):
    rolling_avg = series.rolling(window=window, min_periods=window).mean()
    last_avg = rolling_avg.dropna().iloc[-1]
    future_dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq='D')
    forecast_values = [last_avg] * horizon
    return future_dates, forecast_values


if __name__ == '__main__':
    series = load_daily_sales()
    forecast_dates, forecast_values = build_moving_average_forecast(series)
    create_forecast_plot(series, forecast_dates, forecast_values, 'Simple Moving Average Forecast', OUTPUT_PATH, model_label=f'{WINDOW}-day moving average')
    print(f'Created {OUTPUT_PATH}')
