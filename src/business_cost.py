"""Business-cost analysis of the churn model (retention campaign economics).

Usage: python -m src.business_cost [--contact-cost 2] [--offer-cost 10] [--success-rate 0.30] [--months 12]
Writes reports/business_cost.json.

Cost model (all assumptions are CLI parameters; change them to your company's numbers):
  * every contacted subscriber costs `contact_cost` (handling) + `offer_cost` (a retention credit that
    ANY contacted subscriber can redeem, so false alarms are not free);
  * a contacted true churner is retained with probability `success_rate` and is then worth
    `months` x their own MonthlyCharges in saved revenue; a missed churner is lost revenue.
  Net value(threshold) = success * sum(months * MonthlyCharges over contacted true churners)
                         - (contact_cost + offer_cost) * (#contacted)
  Break-even precision = (contact_cost + offer_cost) / (success * months * mean MonthlyCharges).
The cost-optimal threshold is chosen on VALIDATION and reported once on TEST (no leakage).
"""
from __future__ import annotations
import argparse, json, logging
import numpy as np
from src.config import REPORT_DIR, TARGET
from src.data_pipeline import load_raw, stratified_split
from src.heuristics import heuristic_score, RULE_THRESHOLD
from serving.inference import ChurnScorer


def net_value(y, p, thr, mc, a):
    contact = p >= thr
    tp = contact & (y == 1)
    gain = (a.success_rate * a.months * mc[tp]).sum()
    cost = (a.contact_cost + a.offer_cost) * contact.sum()
    return {"threshold": round(float(thr), 4), "contacted": int(contact.sum()), "contacted_pct": round(100 * contact.mean(), 1),
            "churners_reached": int(tp.sum()), "false_alarms": int((contact & (y == 0)).sum()),
            "expected_saved_revenue": round(float(gain), 0), "campaign_cost": round(float(cost), 0),
            "net_value": round(float(gain - cost), 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contact-cost", type=float, default=2.0)
    ap.add_argument("--offer-cost", type=float, default=10.0)
    ap.add_argument("--success-rate", type=float, default=0.30)
    ap.add_argument("--months", type=float, default=12)
    a = ap.parse_args()
    logging.disable(logging.INFO)
    _, val, test = stratified_split(load_raw())
    sc = ChurnScorer()
    res = {"assumptions": vars(a)}
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    pv = sc.score(val.drop(columns=[TARGET])).churn_probability.to_numpy()
    yv, mv = val[TARGET].to_numpy(), val["MonthlyCharges"].to_numpy()
    best_thr = max(grid, key=lambda t: net_value(yv, pv, t, mv, a)["net_value"])
    res["cost_optimal_threshold_validation"] = float(best_thr)

    y, mc = test[TARGET].to_numpy(), test["MonthlyCharges"].to_numpy()
    X = test.drop(columns=[TARGET])
    p = sc.score(X).churn_probability.to_numpy()
    h = heuristic_score(X)
    top10 = float(np.quantile(p, 0.9))
    rows = {
        "Contact nobody": net_value(y, p, 2.0, mc, a),
        "Contact everybody": net_value(y, p, -1.0, mc, a),
        f"Heuristic rule (>= {RULE_THRESHOLD})": net_value(y, h, RULE_THRESHOLD, mc, a),
        "Champion, F1-tuned threshold": net_value(y, p, sc.threshold, mc, a),
        "Champion, top 10% of scores": net_value(y, p, top10, mc, a),
        "Champion, cost-optimal threshold (from validation)": net_value(y, p, best_thr, mc, a),
    }
    res["test_n"] = int(len(y)); res["strategies"] = rows
    res["test_curve"] = [{"threshold": float(t), "net_value": net_value(y, p, t, mc, a)["net_value"]} for t in grid]
    res["break_even_precision"] = round((a.contact_cost + a.offer_cost) / (a.success_rate * a.months * mc.mean()), 3)
    res["mean_monthly_charges"] = round(float(mc.mean()), 2)
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "business_cost.json").write_text(json.dumps(res, indent=2))
    print(f"Assumptions: {vars(a)}")
    print(f"Cost-optimal threshold (validation): {best_thr}; break-even precision {res['break_even_precision']}")
    for k, v in rows.items():
        print(f"{k:55s} contacted {v['contacted']:6d} ({v['contacted_pct']:5.1f}%)  reached {v['churners_reached']:5d}  net {v['net_value']:>10,.0f}")


if __name__ == "__main__":
    main()
