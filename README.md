# I-94 Hourly Traffic Volume Prediction

Regression models that predict hourly westbound traffic volume on Interstate 94 (Minneapolis–St. Paul, MN) from time and weather features. Compares linear regression, k-nearest neighbors, and a PyTorch MLP against a mean baseline.

![Actual vs predicted traffic, March 5–11, 2018](figures/fig_week.png)

## Dataset

[Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) (UCI Machine Learning Repository): hourly traffic counts from MnDOT ATR station 301 on westbound I-94, October 2012 – September 2018, with weather and holiday fields. 48,204 rows × 9 columns.

The CSV is not included. Download it from the link above (or [Kaggle](https://www.kaggle.com/datasets/anshtanwar/metro-interstate-traffic-volume)) and place it in `data/`.

## Pipeline

**Cleaning**
- Drop rows with temperature outside 222–320 K (10 rows at 0 K)
- Drop rows with `rain_1h` > 400 mm (1 row at 9,831 mm)
- Deduplicate timestamps (7,629 duplicates from multiple weather tags per hour) → 40,564 rows

**Features (20)**
- Time: hour, day of week, month, weekend flag, holiday flag (holiday labels exist only on the midnight row, so the flag is propagated to the whole day)
- Weather: temperature, rain, snow, cloud cover, one-hot `weather_main` (11 columns)

**Split and normalization**
- Chronological split to prevent leakage: train 2012–2016 (25,318), validation 2017 (8,713), test Jan–Sep 2018 (6,533)
- Z-score normalization of numeric features using training statistics only; binary features left as-is
- Target normalized for gradient-based models and converted back for evaluation

## Models

| Model | Implementation | Configuration |
|---|---|---|
| Mean baseline | — | Predicts training mean |
| Linear regression | PyTorch | Full-batch gradient descent, lr 0.1, 2,000 epochs, MSE loss |
| k-nearest neighbors | scikit-learn `KNeighborsRegressor` | k ∈ {1, 3, 5, 10, 15, 20, 30, 50} tuned on validation MAE → k = 10, time features only |
| MLP | PyTorch `nn.Module` | 20 → 128 → 64 → 1, ReLU, MSE loss, Adam (lr 0.001), batch size 100, early stopping on validation loss (patience 10) |

MLP hidden sizes compared on validation MAE: 16–8 (286.7), 64–32 (267.9), 128–64 (259.6).

kNN validation MAE dropped from 512.4 (all 20 features) to 243.0 (5 time features only).

## Results

Test set (January–September 2018):

| Model | MAE (cars/hour) | MSE |
|---|---|---|
| Mean baseline | 1,730.2 | 3,903,432.8 |
| Linear regression | 1,547.2 | 3,120,837.5 |
| **kNN (k = 10, time features)** | **242.1** | **163,731.5** |
| MLP (20–128–64–1) | 257.7 | 171,618.8 |

- kNN reduces MAE by ~86% vs. the baseline; the MLP is within 16 cars/hour of kNN.
- Validation and test MAE are nearly identical for both kNN (243.0 / 242.1) and the MLP (259.6 / 257.7).
- Linear regression underfits: with hour as a single numeric input it cannot model two daily peaks.

![Average hourly traffic, weekdays vs. weekends](figures/fig_hourly.png)
![Average traffic by weather type, rush hour vs. midday](figures/fig_weather.png)

**Observations**
- Hour has the highest correlation with traffic (0.36); weather features are weakly correlated.
- Weekday traffic peaks around 7 AM and 4–5 PM (~6,000 cars/hour).
- Snow lowers rush hour traffic by ~10% and midday by ~7%; rain has little effect.
- Holidays follow a weekend-like pattern (~3,100 vs. ~6,200 cars at 7 AM).
- Only 31 of 2,297 hours labeled "Snow" have a nonzero `snow_1h`, which limits how much the models can learn from snowfall.

## How to Run

```bash
git clone https://github.com/JungeuiLee/i94-traffic-prediction.git
cd i94-traffic-prediction
pip install -r requirements.txt
```

1. Download the dataset CSV into `data/`.
2. Open `i94_traffic_prediction.ipynb` in Jupyter or Google Colab.
3. Update the CSV path in the data loading cell to `data/Metro_Interstate_Traffic_Volume.csv` (skip the Google Drive mount cell if running locally).
4. Run all cells in order.

## Repository Structure

```
├── i94_traffic_prediction.ipynb # cleaning, EDA, feature engineering, models, evaluation
├── figures/                   # generated plots
├── requirements.txt
└── data/                      # dataset CSV (not tracked)
```

## Data Source

J. Hogue, "Metro Interstate Traffic Volume," UCI Machine Learning Repository, 2019. https://doi.org/10.24432/C5X60B
