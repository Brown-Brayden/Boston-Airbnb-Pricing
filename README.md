# Boston Airbnb Pricing

**What should a new Boston Airbnb charge per night?** This project predicts the nightly price of a Boston Airbnb listing from what a host knows before the first booking, and shows honestly how far to trust that estimate. It turns the model into a dashboard a new host can use to pick a starting price range.

- **Live dashboard:** https://boston-airbnb-pricing-x3dba4ttih54prmgjndu6g.streamlit.app/
- **Video walkthrough (3 min):** https://www.youtube.com/watch?v=a2Zn1y1sMP4
- **Notebook:** [`Boston_Airbnb_Pricing.ipynb`](Boston_Airbnb_Pricing.ipynb). Every number, table and figure in the project comes from it.

## Headline result

The model was tested on 591 listings from 228 hosts it never saw during training:

| Method | Typical error (mean absolute error, $ a night) | 95% interval |
|---|---|---|
| Going-rate shortcut: median price for the listing's neighbourhood and room type | $178 | $157 to $200 |
| Gradient-boosted trees (the model behind the dashboard) | **$120** | $106 to $135 |

- The model's error is **33% smaller** than the shortcut's (95% interval 28% to 37%).
- The dashboard's **90% range contained 90.5%** of real prices on held-out listings.
- The range is wide: 0.49× to 2.23× the prediction. A typical $275 estimate comes with $136 to $612.

The notebook prints the headline number in section 3.4 ("cuts test MAE by 33% against the reference") and again in its last cell.

## Using the dashboard

1. Choose a neighbourhood, room type, number of guests, bedrooms and bathrooms, whether the bathroom is shared, the stay length and the number of amenities.
2. The app shows a suggested nightly price, a 90% range, and the model's typical error on unseen listings. A chart shows how the estimate changes with the number of guests.

The range is the middle 90% of the model's errors on held-out listings. Treat the suggestion as a starting point, not a valuation.

## Reproducing the results

The notebook fixes every random step with seed 42, so a rerun gives the same tables.

**Option 1: Google Colab (nothing to install)**

1. Open the notebook in Colab: https://colab.research.google.com/github/Brown-Brayden/Boston-Airbnb-Pricing/blob/main/Boston_Airbnb_Pricing.ipynb
2. Choose **Runtime → Run all**. It takes a few minutes. If the data file isn't next to the notebook, the notebook downloads the same file from Inside Airbnb.
3. Near the end, the notebook packages the dashboard files into `app_bundle.zip`, and Colab may offer it as a download. You can ignore that.

Inside Airbnb replaces its files over time. If the download link stops working, use Option 2, which uses the copy saved in `data/`.

**Option 2: on your own computer (Python 3.11 to 3.13)**

```bash
git clone https://github.com/Brown-Brayden/Boston-Airbnb-Pricing.git
cd Boston-Airbnb-Pricing
pip install -r requirements.txt notebook
jupyter notebook Boston_Airbnb_Pricing.ipynb
```

Then choose **Kernel → Restart & Run All**.

**Run the dashboard locally**

```bash
pip install -r requirements.txt
streamlit run app.py
```

## What's in this repository

| File | What it is |
|---|---|
| `Boston_Airbnb_Pricing.ipynb` | The whole project: cleaning, exploratory analysis, models, evaluation, feature importance, and the code that writes the dashboard files |
| `app.py` | The Streamlit dashboard |
| `model.pkl` | The trained gradient-boosting model, written by the notebook (Part 6) |
| `app_numbers.json` | The model's column list, default values and 90% error range, which the dashboard reads; written by the notebook |
| `requirements.txt` | The exact package versions the notebook and dashboard were run with |
| `data/listings.csv.gz` | Inside Airbnb's Boston listings file, scraped 19 September 2026 |

## Data

- **Source:** [Inside Airbnb](https://insideairbnb.com/get-the-data/), Boston, scraped 19 September 2026 (`listings.csv.gz`). Licensed under CC BY 4.0; credit Inside Airbnb.
- **Size:** 4,368 listings and 90 columns.
- **Modelling sample:** 3,481 listings, after three drops:
  - 882 listings with no price, which are mostly dormant;
  - 4 shared rooms;
  - one implausible price, more than 20 times its room type's median.
- **Features:** only what a new host knows before the first booking: location, room and property type, guests, bedrooms, beds, bathrooms, shared bathroom, number of amenities and minimum stay.
- **Left out:** review scores and host history (a new host has neither), and columns derived from price, which would leak the answer.

## Method in brief

- **Target:** log nightly price. Predictions are converted back to dollars.
- **Split:** by host, so no host has listings in both the training and test sets. 20% of hosts are held out as the test set. A random split would have put 76% of test listings next to a listing from the same host in training.
- **Cross-validation:** 5 folds, also grouped by host, on the training hosts only. It is used to tune and choose the model. The test set was used once.
- **Models:** Ridge regression as the baseline and `HistGradientBoostingRegressor` as the flexible model, both compared with the going-rate shortcut. Both models beat the shortcut by about a third. The test set can't separate the two models from each other.
- **Uncertainty:** 95% bootstrap intervals on test metrics. The dashboard's 90% range comes from the middle 90% of test errors, and its coverage was checked on the other half of the test set.

## Limitations

- **Asking prices, not booked prices.** The model learned what hosts ask, which isn't necessarily what guests pay.
- **One snapshot.** The data are from September 2026. Seasonal swings or changes to Boston's short-term rental rules would shift prices.
- **Rare listing types.** Hotel rooms and homes for ten or more guests are thinly represented.
- **One range width.** The 90% range has the same percentage width for every listing, so it may be too wide for some and too narrow for others.

## Author

Brayden Brown, ECON 3916 (Applied Machine Learning for Economists), Northeastern University, December 2026. An AI assistant (Claude) was used as a co-pilot, as the course allows. The AI methodology appendix submitted with the report documents where it was used and how its output was checked.
