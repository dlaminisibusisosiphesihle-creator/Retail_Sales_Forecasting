from pathlib import Path
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from forecast_utils import load_daily_sales, create_forecast_plot

OUTPUT_PATH = Path(__file__).with_name('arima_forecast.png')
HORIZON = 30


def build_arima_forecast(series, horizon=HORIZON):
    model = ARIMA(series, order=(1, 0, 1))
    result = model.fit()
    forecast = result.forecast(steps=horizon)
    future_dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq='D')
    return future_dates, forecast.tolist()


if __name__ == '__main__':
    series = load_daily_sales()
    forecast_dates, forecast_values = build_arima_forecast(series)
    create_forecast_plot(series, forecast_dates, forecast_values, 'ARIMA Forecast', OUTPUT_PATH, model_label='ARIMA forecast')
    print(f'Created {OUTPUT_PATH}')
