import { useState } from "react";
import evidence from "./featureEvidence.json";
import { Dropdown } from "./Dropdown";
import { pct, type Metric, type Research } from "./model";
import "./featureEvidence.css";

export function CreditTransform() {
  const [raw, setRaw] = useState("620");
  const score = Number(raw);
  const valid = Number.isInteger(score) && score >= 300 && score <= 850;
  const group = Math.floor(score / 10);
  const boundaries = evidence.cutoffs.map((c) => (Math.floor(c) + 1) * 10);
  const points = evidence.cutoffs.filter((c) => group <= c).length;
  return (
    <section className="card transformDemo">
      <div className="row">
        <h2>From credit score to flags</h2>
        <button type="button" onClick={() => setRaw("620")}>
          Reset score
        </button>
      </div>
      <p>
        Try {boundaries[0] - 1} and {boundaries[0]}, then {boundaries[1] - 1} and {boundaries[1]}.
        The cutoffs below were learned from the 16,000 training loans.
      </p>
      <div className="grid">
        <div>
          <div className="row">
            <label htmlFor="demoScore">Credit score</label>
            <input
              id="demoScore"
              type="number"
              min="300"
              max="850"
              value={raw}
              aria-invalid={!valid}
              aria-describedby="demoHelp"
              onChange={(e) => setRaw(e.target.value)}
            />
          </div>
          <input
            type="range"
            min="300"
            max="850"
            aria-label="Adjust credit score"
            value={valid ? score : 620}
            onChange={(e) => setRaw(e.target.value)}
          />
          <div className="row">
            <small>300</small>
            <small>850</small>
          </div>
          <div id="demoHelp">
            {valid ? (
              <strong>
                floor({score} ÷ 10) = {group}
              </strong>
            ) : (
              <span className="error">Enter a whole number from 300 to 850.</span>
            )}
          </div>
        </div>
        <div aria-live="polite">
          {valid && (
            <>
              {evidence.cutoffs.map((cut, i) => (
                <div className="flagRow" key={cut}>
                  <span>Score ≥ {boundaries[i]}</span>
                  <span>
                    {group} {group > cut ? ">" : "≤"} {cut}
                  </span>
                  <strong className={group > cut ? "peach" : ""}>{Number(group > cut)}</strong>
                </div>
              ))}
              <small>
                Credit score adds {points} of 14 possible risk points. Each active flag removes one
                of the two credit score points.
              </small>
            </>
          )}
        </div>
      </div>
    </section>
  );
}

const titles: Record<string, string> = {
  "risk_credit_score_above_64.5": "Credit score ≥ 650",
  "risk_credit_score_above_57.5": "Credit score ≥ 580",
  total_risk_points: "Total risk points",
  "risk_debt_to_income_pct_above_7.5": "Debt-to-income > 35%",
  "risk_debt_to_income_pct_above_9.5": "Debt-to-income > 45%",
  severe_risk_count: "Severe risk count",
  risk_loan_to_balance_missing: "Loan-to-balance ratio unavailable",
  "risk_loan_to_income_above_7.5": "Loan-to-income ratio ≥ 0.8",
  "risk_years_employed_above_4.5": "Employment ≥ 5 years",
  "risk_years_employed_above_1.5": "Employment ≥ 2 years",
};
export function Importance() {
  return (
    <section className="card">
      <h2>Permutation importance</h2>
      <p>
        Shuffling the credit score ≥ 650 flag reduced MLP accuracy by 9.21 percentage points on
        average. Total risk points ranked second.
      </p>
      <small>
        Mean accuracy drop (pp) · {evidence.repeats} shuffles per feature · 4,000 holdout loans
      </small>
      <ol className="evidenceBars">
        {evidence.importance.map(({ feature, drop, sd }) => (
          <li key={feature}>
            <span>{titles[feature] ?? feature}</span>
            <div aria-hidden="true">
              <i style={{ width: pct(drop / 10) }} />
              <b style={{ left: pct((drop - sd) / 10), width: pct((2 * sd) / 10) }} />
            </div>
            <strong>{drop.toFixed(2)} pp</strong>
            <small>± {sd.toFixed(2)}</small>
          </li>
        ))}
      </ol>
      <small>
        Whiskers show one standard deviation. Figure 15a uses the classifier’s default prediction
        rule. The confusion matrix uses 0.54. These values describe model reliance across the
        holdout, not individual causes.
      </small>
      <details>
        <summary>View feature names and values</summary>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Model input</th>
                <th>Mean drop (pp)</th>
                <th>SD (pp)</th>
              </tr>
            </thead>
            <tbody>
              {evidence.importance.map((r) => (
                <tr key={r.feature}>
                  <th scope="row">{r.feature}</th>
                  <td>{r.drop.toFixed(3)}</td>
                  <td>{r.sd.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

export function Ranking({
  models,
  metric,
  metrics,
  select,
}: {
  models: Research["models"];
  metric: Metric;
  metrics: Record<Metric, string>;
  select: (m: Metric) => void;
}) {
  const best = Math.max(...models.map((m) => m[metric]));
  const accuracy = metric === "accuracy";
  return (
    <section className="card">
      <div className="row">
        <h2>Classifier comparison</h2>
        <Dropdown
          label="Benchmark metric"
          value={metric}
          options={(Object.keys(metrics) as Metric[]).map((value) => ({
            value,
            text: metrics[value],
          }))}
          onChange={select}
        />
      </div>
      <p>
        {metrics[metric]} on the holdout · {accuracy ? "0–100%" : "0–1"} scale · Gap to the leader
      </p>
      <ol className="evidenceBars ranking">
        {models.map((m) => (
          <li key={m.name} className={m[metric] === best ? "winner" : ""}>
            <span>{m.name}</span>
            <div aria-hidden="true">
              <i style={{ width: pct(m[metric]) }} />
            </div>
            <strong>{accuracy ? pct(m[metric]) : m[metric].toFixed(4)}</strong>
            <small>
              {m[metric] === best
                ? "Leader"
                : accuracy
                  ? `−${((best - m[metric]) * 100).toFixed(2)} pp`
                  : `−${(best - m[metric]).toFixed(4)}`}
            </small>
          </li>
        ))}
      </ol>
    </section>
  );
}
