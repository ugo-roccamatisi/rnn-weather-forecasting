# Recurrent neural networks for weather forecasting

How far ahead can a small recurrent network forecast the weather at Orly airport? This repository holds a deep learning lab in PyTorch (RNN, GRU and LSTM on measurements taken every 3 hours) and a follow-up study that tests its conclusions with five runs per model, a control training and stronger baselines.

**Article (in French, 5 pages): [report/article_orly.pdf](report/article_orly.pdf)**

![Forecast error against the horizon for temperature, pressure and humidity](docs/horizon.png)

## Results

Temperature error (RMSE, °C) on the test set, June 2020 to January 2023. Every model reads 45 h of measurements and forecasts the next 45 h. Mean of five runs for the networks.

| Model | 3 h | 24 h | 45 h | 45 h, with date and hour |
|---|---|---|---|---|
| Last day repeated | 2.88 | 2.89 | 3.79 | |
| Climatology (date and hour only) | 3.81 | 3.81 | 3.82 | |
| Linear regression | 1.34 | 2.68 | 3.40 | 3.16 |
| GRU trained one step ahead | 1.28 | 2.84 | 3.83 | 3.47 |
| Same, trained longer (control) | 1.27 | 2.76 | 3.72 | 3.43 |
| GRU trained on its own forecasts | 1.32 | 2.56 | 3.19 | 3.02 |
| GRU, all horizons at once | 1.51 | 2.54 | 3.18 | 2.98 |

- **One step ahead is not enough.** At 45 h, a GRU trained to predict the next measurement does no better than climatology and worse than a linear regression.
- **Training on its own forecasts fixes it** (scheduled sampling): the error at 45 h drops by 17%, and the control shows that this does not come from longer training. Forecasting all horizons at once works just as well.
- **Why it works.** The one-step GRU exaggerates departures from normal. Rescaling them after the fact is enough to bring it from 3.83 to 3.12 °C.
- **The margin over a good baseline is modest.** With date and hour as inputs, the GRU beats a linear regression by about 4% on temperature at 45 h, and the gain on pressure is not established.

![Size of the departures from normal and temperature error before and after correction](docs/amplitude.png)

## Contents of the lab

- Background on simple RNNs, unfolding in time, GRU and LSTM equations
- Data exploration and normalization, reshaping into sequences of 16 steps (2 days)
- A first GRU forecaster, compared with the persistence baseline
- Long-term (free-running) forecasting against persistence and daily persistence
- Larger and stacked models
- Improved training: scheduled sampling

## Repository layout

```text
.
├── rnn_weather_forecasting.ipynb   # the lab, executed
├── orly_forecast_study.py          # the study behind the article
├── report/article_orly.pdf         # the article (in French)
├── weather_train.npy               # training data (Orly, 2010 to mid-2020)
├── weather_test.npy                # test data (mid-2020 to early 2023)
├── docs/                           # Figures used in this README
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
jupyter notebook rnn_weather_forecasting.ipynb   # the lab
python orly_forecast_study.py --runs 5           # the study, about 1 h 30 on one CPU core
```

## Data

Essential SYNOP data from the World Meteorological Organization (Orly station), available as open data on [OpenDataSoft](https://public.opendatasoft.com/explore/dataset/donnees-synop-essentielles-omm/information/), filtered and prepared for the lab.

## Context

Lab of the deep learning course at Centrale Lille, extended with a personal study. The lab statement and starter code were provided by the teaching staff; the implementation, experiments and analysis are my own. More on my [portfolio](https://ugo-roccamatisi.github.io).
