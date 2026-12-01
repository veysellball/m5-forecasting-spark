# Forecast Report: Can Store Replenishment Trust a 28-Day Forecast?

## Recommendation
Use the LightGBM forecast for **store-level staffing, finance planning, and high-velocity core items**, and rely on **P90 quantile forecasts** for safety-stock ordering; keep **new, lumpy/intermittent, and event-driven items** under human planner review.

## The answer in one line
On the backtest folds (F1 & F2), LightGBM reduced **store-level Dollar-WAPE by 23–37%** compared to "copy last week" (Seasonal Naive: **6.74% vs. 10.67%** on F2; **7.40% vs. 9.58%** on F1), and achieved **4.51% WAPE across all stores** and **7.42% WAPE at the store level** on the holdout evaluation, while item-level daily demand remains noisy (**75.15% WAPE**).

## How much better, in money
- **All-Stores Dollar-WAPE:** **4.51%** on holdout (**4.23% vs. 7.16%** Seasonal Naive on F1; **4.72% vs. 8.43%** on F2 — a **41–44% relative error reduction**)
- **Store-level WAPE:** **7.42%** on holdout (**7.40% vs. 9.58%** on F1; **6.74% vs. 10.67%** on F2) — reliable for store staffing, receiving capacity, and cash-flow planning
- **Item-level WAPE:** **75.15%** on holdout (**82.45% vs. 94.42%** on F1; **80.15% vs. 93.89%** on F2) — daily item-level point forecasts alone are too noisy for automated ordering without safety buffers; **top 20% of series account for 50.7% of total dollar error**
- **Department breakdown (Revenue vs. Dollar Error Share):**
  - `FOODS_3`: **34.93%** of revenue / **28.60%** of dollar error (stronger relative accuracy on high-volume staples)
  - `HOUSEHOLD_1`: **22.94%** of revenue / **22.42%** of dollar error
  - `FOODS_2`: **15.52%** of revenue / **14.91%** of dollar error
  - `HOBBIES_1`: **12.24%** of revenue / **14.79%** of dollar error (higher relative error on slower-moving discretionary items)

## What to order: the P90
- The **80% prediction interval (P10–P90)** achieved **87.64% empirical coverage** on the holdout window (exceeding the 80% nominal target, with pinball losses of **0.136** for P10 and **0.313** for P90).
- Using **P90** as the order-up-to target provides strong protection against stock-outs on high-volume items, while avoiding the over-ordering that would occur if planners padded point forecasts with ad-hoc rules.

## Where NOT to trust it (hand these to a planner)
1. **New items:** Items with short or zero sales history lack valid 28-day lags and rolling means; route to buyer/planner judgment.
2. **Lumpy / intermittent items:** Slow-moving items (e.g., `HOBBIES_1`, `HOBBIES_2`) have high item-level WAPE and erratic zero/non-zero spikes.
3. **Unseen events & promotions:** One-off local events or unprecedented promotional mechanics not represented in historical calendar/SNAP features.
4. **Beyond 28 days:** Forecast accuracy degrades as the horizon extends past the 28-day operational window; do not extrapolate for long-term strategic buys.

## How we know (and how sure we are)
- **3 rolling backtest folds** (each 28 days), evaluated strictly out-of-time with no future data used.
- Model selection and tuning were performed on the first two folds and reported on the third, unseen holdout fold.
- Automated **leakage tests** run on every code change via CI (`pytest`) to ensure lag and rolling features never peek into the target window.

## Limitations
- **Known future prices:** The model assumes `sell_price` is known in advance for the 28-day horizon (valid when price schedules are set ahead of time, invalid for reactive markdowns).
- **Level-12 WRMSSE focus:** Evaluation focuses on bottom-level (item-store) and rolled-up WAPE rather than the full 12-level official M5 hierarchy.
- **Correlations, not elasticities:** SHAP feature attributions explain what the model uses to predict demand, not causal price elasticities (price changes often coincide with promotions).
- **Baseline & inventory-cost sign-off:** While LightGBM beats Seasonal Naive by 23–37% at the store level on F1/F2, the pilot should still quantify the exact **extra units held under P90 vs. P50** to confirm holding-cost trade-offs before network-wide rollout.

## Recommended next step
Run a **4-week controlled pilot in 2 stores**: split eligible core items into **model-driven P90 orders** vs. **business-as-usual planner orders**, and measure **stock-out rate, waste/spoilage, and planner override rate** before scaling network-wide.
