# Retail Sales Forecasting

Python project forecasting grocery sales using historical transaction data. 
Compares simple moving average, ARIMA, and Prophet models to predict future demand.

## How to Run
Run scripts from the project folder:

python preprocess.py  
python moving_average.py  
python arima_forecast.py  
python prophet_forecast.py  

## Requirements
- Python 3
- pandas
- matplotlib
- statsmodels
- prophet

## Scripts
### preprocess.py
Cleans and aggregates transaction data into daily sales.

### moving_average.py
Applies a simple moving average forecast.

### arima_forecast.py
Fits ARIMA model and generates forecasts.

### prophet_forecast.py
Uses Prophet to capture seasonality and holidays.

## Outputs
- sales_trend.png  
- moving_average.png  
- arima_forecast.png  
- prophet_forecast.png  
- comparison.png
