# Hyderabad PM2.5 Forecasting: ML vs Classical Models vs Baselines

A 7-day-ahead PM2.5 forecasting and anomaly-detection project on real Indian air-quality data. A Random Forest on lag features (with optional Isolation Forest cleaning) is compared against ARIMA, SARIMA, Prophet and four simple baselines under a **fair, blind 7-day rolling evaluation**. The project also flags anomalous days, checks whether its uncertainty band is trustworthy, and produces a final 7-day forecast.

## Problem

Given only past readings, how well can we forecast the coming week's PM2.5 in Hyderabad, and does a machine-learning model actually beat simple baselines? Forecasts and anomaly flags like these can feed early warnings and automated alerts.

## Dataset

- **Source:** [Air Quality Data in India (2015-2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india), `city_day.csv` on Kaggle.
- **Subset used:** Hyderabad only, daily PM2.5 up to 1 July 2020.

> Download `city_day.csv` from Kaggle and place it next to the notebook.

## Approach

1. **Prepare the series:** filter Hyderabad, sort by date, resample to daily frequency, fill gaps with time-based interpolation.
2. **Features (Random Forest):** PM2.5 lags (1, 2, 3, 7 days), 7- and 14-day rolling means (shifted so they only use past values), month and day of week.
3. **Recursive forecasting:** the Random Forest predicts one day, feeds the prediction back in as the next lag, and repeats for 7 days, so it never sees actual values inside the forecast window.
4. **Fair evaluation:** four consecutive blind 7-day windows (28 forecast days). Each window trains only on data before it.
5. **Models compared:**
   - Machine learning: Random Forest, and Random Forest with Isolation Forest outlier cleaning of the training data
   - Classical: ARIMA (2,1,2) and SARIMA (1,1,1)(1,1,1,7) with weekly seasonality
   - Prophet with yearly/weekly seasonality and Indian holidays
   - Baselines: Naive (last day), Seasonal Naive (last week), 7-day Window Average, Historic Average
6. **Anomaly detection:** an Isolation Forest fitted on past data flags unusual days in each test window, highlighted on a plot as candidates for automated alerts.
7. **Uncertainty check:** the Random Forest's tree-spread band is tested against the backtest. If it under-covers, a backtest-calibrated band (90th percentile of absolute errors) is used instead.
8. **Final forecast:** the Random Forest + Isolation Forest model is retrained on all data and forecasts the 7 days after the dataset ends.

## Results

--- 7-day blind forecast leaderboard (28 days) ---
_________________________________________________________________________________
  |              Model              |   Type     | MAE (µg/m³) |  RMSE (µg/m³)  |
--|---------------------------------|------------|-------------|----------------|
1 | RF + Isolation Forest cleaning  |     ML     |     4.79    |      5.64      |
2 |                 Random Forest   |     ML     |     4.92    |      5.75      |
3 |         Window Average (7-day)  |  Baseline  |     5.10    |      6.20      |
4 |        SARIMA (1,1,1)(1,1,1,7)  | Classical  |     5.85    |      7.37      |
5 |                  ARIMA (2,1,2)  | Classical  |     6.14    |      7.63      |
6 |        Prophet (+ IN holidays)  |  Prophet   |     7.42    |      8.17      |
7 |              Naive (last day)   |  Baseline  |     7.18    |      8.20      |
8 |     Seasonal Naive (last week)  |  Baseline  |     7.26    |      8.21      |
9 |              Historic Average   |  Baseline  |     28.07   |      28.49     |
---------------------------------------------------------------------------------

Best model     : RF + Isolation Forest cleaning (RMSE 5.64)
Best baseline  : Window Average (7-day) (RMSE 6.20)
Improvement over the best baseline: 9.0% in RMSE


<Figure size 1300x550 with 1 Axes><img width="1289" height="539" alt="image" src="https://github.com/user-attachments/assets/c099c0ff-1f98-4c00-b2f9-6d64ea42707b" />


## Key lessons

- **Fair comparison matters.** The final protocol gives every model the same blind task.
- **Always compare with baselines.** A simple moving average can come close to far more complex models, so improvements should be measured against the best baseline, not the weakest.

## Limitations

- Only 28 forecast days (four windows), so rankings may change in other periods.
- The test days fall shortly after India's COVID-19 lockdown, an unusual period, so results may not generalise to normal conditions.
- Gaps were interpolated across the whole series before splitting, which can leak a little future information.
- Anomaly detection is unsupervised and unevaluated; with `contamination=0.05`, about 5% of days are flagged by design.
- The calibrated band pools all horizons and uses 28 errors, so it is a rough guide.
- The final forecast is a demonstration on historical data, not a live system.
- Hyperparameters were not tuned.

## Tech stack

Python, pandas, NumPy, scikit-learn (Random Forest, Isolation Forest), statsmodels (ARIMA/SARIMA), Prophet, Matplotlib

## How to run

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels prophet jupyter
jupyter notebook hyderabad_pm25_forecasting.ipynb
```

Make sure `city_day.csv` is in the same directory and run all cells from top to bottom.

## Possible next steps

- Time-series cross-validation over many more windows
- Add co-pollutant lags (PM10, NO2) as features
- Compare flagged anomalies with known events (Diwali, crop-burning season)
- Hyperparameter tuning and multi-city comparison
