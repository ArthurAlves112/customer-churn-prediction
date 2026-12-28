# ChurnAI: Customer Churn Prediction

A machine learning dashboard that finds which telecom customers are likely to leave, explains why, and suggests what to do about it.

**[Open the live demo](https://customer-churn-prediction-fektyxak4joqnbnvmxwhfm.streamlit.app)**

**Python · scikit-learn · Streamlit · Plotly**

![Overview page](docs/screenshots/overview.png)

## At a glance

- Finds **76% of the customers who leave**, measured on 1,407 customers the model never saw.
- Compares four algorithms with cross-validation and picks one by a rule fixed in advance.
- Explains every prediction exactly, not approximately.
- Reports what did *not* improve as plainly as what did.

## Features

| Page | What it does |
|---|---|
| **Overview** | Churn rate, revenue at risk, recommended actions and a ranked contact list |
| **Churn patterns** | Filters and interactive charts for comparing customer groups |
| **Customer segments** | Four groups found with K-Means clustering, each with a retention plan |
| **Single customer** | Live churn estimate, the reasons behind it, "what if" retention ideas and a downloadable report |
| **Batch scoring** | Upload a CSV, see which rows need fixing, download risk scores and main reasons |
| **Performance** | Model comparison, ROC and calibration curves, a threshold explorer, a campaign value calculator and fairness checks |
| **Monitoring** | Data drift checks (PSI), plus accuracy when outcomes are known |

## Screenshots

| Single customer | Model performance |
|---|---|
| ![Single customer](docs/screenshots/predict.png) | ![Performance](docs/screenshots/performance.png) |
| **Customer segments** | **Monitoring (simulated shift)** |
| ![Segments](docs/screenshots/segments.png) | ![Monitoring](docs/screenshots/monitoring.png) |
| **Churn patterns** | **Batch scoring** |
| ![Patterns](docs/screenshots/patterns.png) | ![Batch](docs/screenshots/batch.png) |

## Results

All models were scored on the same 1,407 held-out customers. Each uses its own decision threshold, chosen on training data.

| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Logistic Regression (selected)** | **0.853 ± 0.006** | **0.841** | 0.751 | 0.522 | **0.762** | 0.620 |
| Gradient Boosting | 0.850 ± 0.005 | 0.840 | 0.763 | 0.537 | 0.767 | 0.632 |
| Random Forest | 0.849 ± 0.005 | 0.839 | 0.746 | 0.515 | 0.783 | 0.621 |
| Extra Trees | 0.844 ± 0.005 | 0.829 | 0.738 | 0.505 | 0.757 | 0.606 |
| First version of this project | – | 0.836 | 0.804 | 0.648 | 0.572 | 0.608 |
| Always guess "stays" | – | 0.500 | 0.734 | – | 0.000 | – |

Confusion matrix for the selected model:

| | Not flagged | Flagged |
|---|---|---|
| **Stayed** | 772 | 261 |
| **Left** | 89 | 285 |

### Why Logistic Regression?

The selection rule was: take the simplest model whose cross-validated ROC-AUC is within one standard error of the best. Logistic Regression had the best score *and* is the simplest. On the test set, Gradient Boosting has a slightly higher F1. Switching because of that would mean using the test set to choose, which would make the final numbers untrustworthy.

### What really improved over the first version?

- **Recall rose from 57% to 76%, mostly because of the threshold.** Flagging customers from 31% instead of 50% catches more leavers. The first model would reach 75% at the same threshold.
- **Accuracy fell from 80% to 75%.** That is the price of catching more leavers. Accuracy is a poor guide here, since always guessing "stays" scores 73%.
- **Ranking skill barely changed.** ROC-AUC rose by 0.005, with a 95% interval that just touches zero, so it could be chance.

## How it works

1. **Clean.** `TotalCharges` is blank for 11 brand-new customers. They have not been billed, so it is set to 0 instead of deleting them.
2. **Split.** 20% of customers are set aside before anything is learned.
3. **Engineer features.** Each idea had to earn its place in cross-validation on the training data:
   - *Kept:* the logarithm of tenure, because early months matter most (Logistic Regression ROC-AUC 0.846 → 0.853).
   - *Dropped:* total charges (duplicates tenure × monthly charge), gender (no signal), and add-on counts and interactions (no gain).
   - *Dropped for Logistic Regression:* monthly charge. The services a customer has almost determine it, and it received a misleading negative weight.
4. **Tune.** Grid search with 5-fold stratified cross-validation. Scaling and encoding live inside the pipeline, so they never see validation data.
5. **Choose the threshold.** The value with the best F1 on out-of-fold training predictions.
6. **Test once.** Final scores come with bootstrap 95% intervals: ROC-AUC 0.819–0.861, recall 72–81%.

**Explainability.** Each feature's effect is its weight × (customer's value − average value). For a linear model this is exact, and matches SHAP values when features are treated as independent.

**Honest dashboard scores.** Every customer shown in the dashboard was scored by a model that was not trained on them.

## Run it yourself

You need Python 3.12 or 3.13.

```bash
git clone https://github.com/ArthurAlves112/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Other commands:

```bash
python train_model.py          # retrain and re-evaluate everything (about a minute)
python inspect_data.py         # data-quality report
pip install -r requirements-dev.txt && pytest    # run the tests
```

### Deploy for free on Streamlit Community Cloud

1. Push this repository to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), create an app from the repository with `app.py` as the main file.
3. Under advanced settings, choose Python 3.13.

No API keys or paid services are needed.

## Project structure

```
app.py                 Dashboard entry point and navigation
views/                 One file per dashboard page
churn/
  config.py            Paths, columns and allowed values
  data.py              Loading, cleaning, splitting, upload validation
  features.py          Feature engineering and preprocessing
  train.py             Tuning, selection and evaluation
  model.py             Saved model: predict, risk level, explain
  evaluate.py          Metrics, bootstrap intervals, campaign value
  segments.py          K-Means customer segments
  retention.py         Retention ideas and business findings
  monitoring.py        Data drift
  reports.py           CSV and HTML downloads
  ui.py                Shared charts and styling
models/                Trained model, metrics and customer scores
data/                  Telco customer churn dataset
tests/                 Automated tests, including every dashboard page
churn_model.pkl        First version of the model, kept as a baseline
```

```mermaid
flowchart LR
    A[Customer CSV] --> B[Clean and split]
    B --> C[Cross-validate 4 models]
    C --> D[Pick model and threshold]
    D --> E[Test once]
    D --> F[Saved model]
    F --> G[Streamlit dashboard]
    E --> G
```

## Limitations

- **One public sample.** The data describes a fictional telecom company. Real results will differ.
- **No dates.** It is a single snapshot, so the model estimates *whether* someone leaves, not *when*, and cannot show trends over time.
- **About half of flagged customers would have stayed.** Use the flag to prioritise contact, not as a verdict.
- **Associations, not causes.** The retention ideas show how similar customers behave. Only an experiment can prove an offer works.
- **Uneven across age groups.** Senior citizens are flagged more often (65% against 34%) and ranked less accurately (ROC-AUC 0.78 against 0.84).
- **Monitoring runs on demand.** It does not store history.

## Possible next steps

- Run an A/B test of retention offers and model who responds to them.
- Use dated records to predict time until churn.
- Save monitoring results to a database and schedule the checks.

## Data

IBM's sample Telco Customer Churn dataset: 7,043 customers and 21 columns.
