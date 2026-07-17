from pathlib import Path
import pandas as pd
from prophet import Prophet
from forecast_utils import load_daily_sales, create_forecast_plot

OUTPUT_PATH = Path(__file__).with_name('prophet_forecast.png')
COMPARISON_PATH = Path(__file__).with_name('comparison.png')
HORIZON = 30


def build_prophet_forecast(series, horizon=HORIZON):
    prophet_df = pd.DataFrame({'ds': series.index, 'y': series.values})
    model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=False)
    model.fit(prophet_df)
    future = model.make_future_dataframe(periods=horizon, freq='D')
    forecast = model.predict(future)
    forecast_dates = forecast['ds'].tail(horizon)
    forecast_values = forecast['yhat'].tail(horizon).tolist()
    return forecast_dates, forecast_values


def create_comparison_plot(series, moving_average, arima, prophet):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 5))
    plt.plot(series.index, series.values, label='Actual sales', color='royalblue', linewidth=1.8)
    plt.plot(moving_average['date'], moving_average['forecast'], label='Moving Average', linestyle='--', color='darkorange')
    plt.plot(arima['date'], arima['forecast'], label='ARIMA', linestyle='--', color='crimson')
    plt.plot(prophet['date'], prophet['forecast'], label='Prophet', linestyle='--', color='green')
    plt.title('Forecast Comparison')
    plt.xlabel('Date')
    plt.ylabel('Total Sales ($)')
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(COMPARISON_PATH, dpi=150)
    plt.close()


if __name__ == '__main__':
    series = load_daily_sales()
    forecast_dates, prophet_values = build_prophet_forecast(series)
    create_forecast_plot(series, forecast_dates, prophet_values, 'Prophet Forecast', OUTPUT_PATH, model_label='Prophet forecast')

    from moving_average import build_moving_average_forecast
    from arima_forecast import build_arima_forecast

    moving_dates, moving_vals = build_moving_average_forecast(series)
    arima_dates, arima_vals = build_arima_forecast(series)

    comparison_df = pd.DataFrame({
        'date': list(moving_dates) + list(arima_dates) + list(forecast_dates),
        'forecast': list(moving_vals) + list(arima_vals) + list(prophet_values),
        'model': ['Moving Average'] * len(moving_dates) + ['ARIMA'] * len(arima_dates) + ['Prophet'] * len(forecast_dates),
    })

    # Keep one forecast per date for the comparison chart by using the last 30 days of each model's horizon.
    comparison_df = comparison_df.groupby('date', as_index=False).last()
    comparison_df = comparison_df.sort_values('date')
    create_comparison_plot(series, comparison_df[comparison_df['model'] == 'Moving Average'][['date', 'forecast']], comparison_df[comparison_df['model'] == 'ARIMA'][['date', 'forecast']], comparison_df[comparison_df['model'] == 'Prophet'][['date', 'forecast']])
    print(f'Created {OUTPUT_PATH} and {COMPARISON_PATH}')
