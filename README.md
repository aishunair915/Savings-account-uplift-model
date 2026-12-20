# Savings-account-uplift-model
Using a study analyzing bank data to decide whether certain demographics should be targeted for a savings account.
# Who Benefits from Commitment Savings? A Causal ML Uplift Model

**Live app:** https://savings-account-uplift-model-qt3f2sfdguraclk4sf2vva.streamlit.app
**Stack:** Python, pandas, statsmodels, scikit-learn, XGBoost, EconML, scikit-uplift, Streamlit

![Qini curve](reports/figures/qini.png)

## The question
Banks spend money marketing savings products, but most people offered one don't benefit.
Using a randomized experiment at a Philippine bank (1,777 clients), I built machine learning
models to estimate who actually saves more when offered a commitment savings account
(a product that locks savings until a goal is reached).

## Key results
- **The offer worked:** it raised the share of clients whose savings grew >20% from
  10.7% to about 20% (+9.6 points, 95% CI 5.7–13.5, p < 0.001).
- **Replicated the published result:** my regression matched the paper's treatment
  coefficient (411, robust SE 244) on the same 1,777-client sample.
- **The product drives the effect, not the sales pitch:** a savings pep talk alone had no
  significant effect (+3.3 points, p = 0.13), while the account added +6.4 points beyond
  the pep talk (p = 0.003), about two-thirds of the total effect.
- **Targeting:** the simplest model (logistic S-learner) performed best. The top 30% it
  targeted showed an effect of 0.131 vs. 0.096 on average ⚠, but bootstrapping showed this
  edge was not statistically reliable at this sample size.
- **Who benefits:** the effect was positive in nearly every subgroup, and looked larger for
  clients with active accounts (0.134 vs. 0.079) and time-consistent clients (0.122 vs. 0.025) ⚠.
  These differences have overlapping confidence intervals, so they are patterns to test, not proof.

## Method
1. **Treatment = random assignment to the offer** (intent-to-treat), not account take-up,
   since take-up was self-selected.
2. Filtered to the 1,777 experiment clients and used only features measured **before** the
   offer, to avoid data leakage.
3. Balance check and A/B test with robust standard errors; replicated the paper's regression.
4. Trained S-learners and T-learners (logistic regression, XGBoost) and a causal forest,
   using 5-fold cross-fitting so every prediction comes from a model that never saw that client.
5. Evaluated with quintile tables, Qini curves, uplift in the top 30%, and bootstrap intervals.
6. Interpreted results with subgroup effects and a decision-tree summary of the model.
7. Built a profit simulation and an interactive Streamlit app.

## Limitations
- Small sample (1,311 clients in the offer-vs-control comparison): individual predictions are
  noisy, and no model beat random targeting with statistical reliability.
- One bank, one country, early 2000s: results may not transfer directly.
- Cost and value figures in the targeting simulation are assumptions; the app lets users change them.
- `impatient_mon01` takes values 0, 1 and 2 with no documented labels, so it was one-hot
  encoded rather than treated as ordered.

## How this applies to fintech
The same approach decides who gets a credit card offer, a cashback promotion, or a retention
incentive. Instead of targeting everyone, uplift modeling targets customers whose behavior
an offer actually changes, saving marketing spend.

## Data
Ashraf, Karlan & Yin (2006), "Tying Odysseus to the Mast: Evidence from a Commitment Savings
Product in the Philippines," *Quarterly Journal of Economics*. Public replication data on
Harvard Dataverse. The data is not included in this repo; see `data/README.md` to download it.

## Run it yourself
1. `pip install -r requirements.txt`
2. Download the data into `data/raw/` (see `data/README.md`)
3. Run the notebooks in order: `01_data_cleaning` → `02_ab_test` → `03_uplift_models` → `04_evaluation_interpretation`
4. `streamlit run app/streamlit_app.py`