from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).with_name('grocery_transactions.csv')
OUTPUT_CSV = Path(__file__).with_name('daily_sales.csv')
OUTPUT_PLOT = Path(__file__).with_name('sales_trend.png')


def preprocess_sales():
    df = pd.read_csv(DATA_PATH)
    df['transaction_datetime'] = pd.to_datetime(df['transaction_datetime'])
    df['revenue'] = df['quantity'] * df['unit_price']

    daily = (
        df.assign(date=df['transaction_datetime'].dt.floor('D'))
          .groupby('date', as_index=False)['revenue']
          .sum()
          .rename(columns={'revenue': 'total_sales'})
          .sort_values('date')
    )

    full_date_range = pd.date_range(daily['date'].min(), daily['date'].max(), freq='D')
    daily = (
        pd.DataFrame({'date': full_date_range})
          .merge(daily, on='date', how='left')
          .fillna({'total_sales': 0.0})
    )

    daily.to_csv(OUTPUT_CSV, index=False)
    return daily


def plot_sales_trend(daily):
    plt.figure(figsize=(12, 5))
    plt.plot(daily['date'], daily['total_sales'], color='royalblue', linewidth=1.8)
    plt.title('Daily Grocery Sales Trend')
    plt.xlabel('Date')
    plt.ylabel('Total Sales ($)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=150)
    plt.close()


if __name__ == '__main__':
    daily = preprocess_sales()
    plot_sales_trend(daily)
    print(f'Created {OUTPUT_CSV} and {OUTPUT_PLOT}')
