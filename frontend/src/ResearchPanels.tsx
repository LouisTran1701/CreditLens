import { CreditTransform, Importance, Ranking } from "./FeatureEvidence";
import { Dropdown } from "./Dropdown";
import { useState } from "react";
import {
  number,
  pct,
  type Research,
  type NumericSeries,
  type Group,
  type Evaluation,
  type Exploration,
  type Metric,
} from "./model";

const mlp = "Neural Network (MLP)";
const rate = (g: Group) => g.defaults / g.count;
const interval = (g: Group) => g.wilson95.map((v) => pct(v)).join(" – ");
function Missing() {
  return (
    <p className="card" role="status">
      Data unavailable. This research section could not be verified.
    </p>
  );
}
function Intro({ children, training = false }: { children: string; training?: boolean }) {
  return (
    <div className="finding">
      <small>
        {training ? "Training set · 16,000 loans" : "Holdout before refit · 4,000 loans"}
      </small>
      <h2>{children}</h2>
    </div>
  );
}
function RateRow({ name, g }: { name: string; g: Group }) {
  return (
    <tr>
      <th scope="row">{name}</th>
      <td>{number(g.count)}</td>
      <td>{number(g.defaults)}</td>
      <td>{pct(rate(g))}</td>
      <td>{interval(g)}</td>
    </tr>
  );
}
function RateHeader() {
  return (
    <thead>
      <tr>
        <th>Group</th>
        <th>Loans</th>
        <th>Defaults</th>
        <th>Rate</th>
        <th>95% Wilson interval</th>
      </tr>
    </thead>
  );
}
const features = {
  credit_score: [
    "Credit Score",
    "Rates fell after 574 and again after 650, then stayed near 21–24%.",
    2,
  ],
  debt_to_income_pct: [
    "Debt-to-Income (DTI)",
    "Above 36.2% DTI, the rate rose from 32.0% to 47.6% and reached 67.5% in D10.",
    7,
  ],
  age: [
    "Age (years)",
    "Rates fluctuated around the training mean without a consistent age trend.",
    0,
  ],
  income: ["Annual Income", "The lowest income decile had the highest default rate at 47.4%.", 0],
  loan_amount: [
    "Loan Amount",
    "The rate climbed from 45.2% to 62.4% in the largest loan decile.",
    9,
  ],
  num_dependents: [
    "Dependents",
    "Rates stayed between 36.6% and 40.7% across dependent counts.",
    0,
  ],
  years_employed: [
    "Employment Duration (years)",
    "Rates fell from 52.9% to 38.4% across the 1.8-year boundary.",
    3,
  ],
  account_balance: [
    "Account Balance",
    "Rates fell from 46.2% in D1 to about 32% in the top three deciles.",
    0,
  ],
  num_prev_loans: [
    "Previous Loans",
    "Rates rose from 34.5% for five previous loans to 44.5% for six.",
    6,
  ],
  monthly_expenses: [
    "Monthly Expenses",
    "The lowest expense decile had the highest default rate at 46.3%.",
    0,
  ],
  application_year: [
    "Application Year",
    "Early years had fewer loans and wider confidence intervals.",
    0,
  ],
  loan_duration_months: [
    "Loan Term (months)",
    "Rates rose from 36.1% at 48 months to 44.4% at 60 months.",
    4,
  ],
} as const;
type Feature = keyof typeof features;
function FeatureChart({
  data,
  initial,
}: {
  data: Exploration;
  initial: "credit_score" | "debt_to_income_pct";
}) {
  const [feature, select] = useState<Feature>(initial);
  const getSeries = (k: Feature) =>
    k === "credit_score" || k === "debt_to_income_pct" ? data[k] : data.additional?.[k];
  const groups = getSeries(feature);
  return (
    <section className="card rates">
      <Dropdown<Feature>
        label={initial === "credit_score" ? "First numerical feature" : "Second numerical feature"}
        value={feature}
        onChange={select}
        options={(Object.keys(features) as Feature[])
          .filter(getSeries)
          .map((k) => ({ value: k, text: features[k][0] }))}
      />
      {groups ? (
        <Rates key={feature} feature={feature} groups={groups} baseline={rate(data)} />
      ) : (
        <Missing />
      )}
    </section>
  );
}

function Rates({
  feature,
  groups,
  baseline,
}: {
  feature: Feature;
  groups: NumericSeries;
  baseline: number;
}) {
  const [title, summary, start] = features[feature];
  const [index, setIndex] = useState<number>(start);
  if (!groups.bins?.[index]) return <Missing />;
  const { bins } = groups;
  const selected = bins[index];
  const discrete = groups.grouping === "values";
  const credit = feature === "credit_score";
  const dti = feature === "debt_to_income_pct";
  const year = feature === "application_year";
  const tick = (i: number) => (discrete ? String(bins[i].low) : `D${i + 1}`);
  const label = (i: number) =>
    discrete
      ? tick(i)
      : `${tick(i)} · ${i ? "(" : "["}${number(bins[i].low)}, ${number(bins[i].high)}]${dti ? "%" : ""}`;
  // Match the notebook's Wilson-based limits while keeping the training mean on screen.
  const min = 100 * Math.min(baseline, ...bins.map((b) => b.wilson95[0]));
  const max = 100 * Math.max(baseline, ...bins.map((b) => b.wilson95[1]));
  const pad = Math.max(1, (max - min) * 0.12);
  const low = Math.max(0, min - 1.4 * pad);
  const high = Math.min(100, max + pad);
  const step = [2, 5, 10, 20].find((n) => (high - low) / n <= 8) ?? 20;
  const ticks: number[] = [];
  for (let t = Math.ceil(low / step) * step; t <= high; t += step) ticks.push(t);
  const countMax = 4.5 * Math.max(...bins.map((b) => b.count));
  const countStep = Math.ceil(countMax / 4000) * 1000;
  const width = 58 / bins.length;
  const x = (i: number) => (100 * (i + 0.5)) / bins.length;
  const y = (v: number) => (100 * (high - 100 * v)) / (high - low);
  const points = (values: number[]) => values.map((v, i) => `${x(i)},${y(v)}`);
  const ribbon = [
    ...points(bins.map((b) => b.wilson95[0])),
    ...points(bins.map((b) => b.wilson95[1])).reverse(),
  ];
  const edges = credit ? [1, 4] : dti ? [6] : [];
  const previous = bins[index - 1];
  const change = previous ? rate(selected) - rate(previous) : 0;
  return (
    <>
      <p>{summary}</p>
      <div className="row axisTitles">
        <span>Default rate</span>
        <span>Loans</span>
      </div>
      <div className={year ? "plot years" : "plot"}>
        {ticks.map((v) => (
          <span key={v} style={{ top: `${y(v / 100)}%` }}>
            <small>{v}%</small>
          </span>
        ))}
        {[0, countStep, countStep * 2, countStep * 3]
          .filter((n) => n <= countMax)
          .map((n) => (
            <small key={n} className="countTick" style={{ bottom: pct(n / countMax) }}>
              {number(n)}
            </small>
          ))}
        <svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">
          {bins.map((b, i) => (
            <rect
              key={b.low}
              x={x(i) - width / 2}
              width={width}
              y={100 - (100 * b.count) / countMax}
              height={(100 * b.count) / countMax}
              fill="#e2e8f0"
              stroke="#cbd5e1"
              strokeWidth=".7"
            />
          ))}
          {edges.map((i) => (
            <line
              key={i}
              x1={x(i + 0.5)}
              x2={x(i + 0.5)}
              y1="0"
              y2="100"
              stroke="#94a3b8"
              strokeDasharray="3 4"
            />
          ))}
          <polygon points={ribbon.join(" ")} fill="#2563eb" opacity=".18" />
          <line
            x1="0"
            x2="100"
            y1={y(baseline)}
            y2={y(baseline)}
            stroke="#dc2626"
            strokeDasharray="6 4"
            strokeWidth="1.6"
          />
          <polyline
            points={points(bins.map(rate)).join(" ")}
            fill="none"
            stroke="#2563eb"
            strokeLinejoin="round"
            strokeWidth="3"
          />
        </svg>
        {edges.map((i) => (
          <strong key={i} style={{ left: `${x(i + 0.5)}%` }}>
            {credit ? bins[i].high : `${bins[i].high.toFixed(1)}%`}
          </strong>
        ))}
        {bins.map((g, i) => (
          <button
            type="button"
            key={g.low}
            aria-pressed={i === index}
            aria-label={`${title} ${label(i)}, ${pct(rate(g))} default, ${g.count} loans`}
            onClick={() => setIndex(i)}
            onFocus={() => setIndex(i)}
            onPointerEnter={() => setIndex(i)}
          >
            <i style={{ top: `${y(rate(g))}%` }} />
            <small>{tick(i)}</small>
          </button>
        ))}
      </div>
      <div className="inspectRate">
        <strong>
          {label(index)} · {pct(rate(selected))}
        </strong>
        <span>
          {number(selected.defaults)} defaults in {number(selected.count)} loans
        </span>
        <small>95% Wilson interval · {interval(selected)}</small>
        <small>
          {previous
            ? `${change > 0 ? "+" : ""}${(100 * change).toFixed(2)} percentage points vs ${tick(index - 1)}`
            : "First group · lowest values"}
        </small>
      </div>
      <details>
        <summary>All groups and intervals</summary>
        <small>
          {number(groups.missing)} missing ·{" "}
          {discrete
            ? "Grouped by observed value."
            : "Each band includes its upper end. D1 also includes its lower end."}
        </small>
        <div className="scroll">
          <table>
            <RateHeader />
            <tbody>
              {bins.map((g, i) => (
                <RateRow key={g.low} g={g} name={label(i)} />
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </>
  );
}
const missingFields = {
  account_balance: "Account balance",
  years_employed: "Employment duration",
  education_level: "Education level",
  marital_status: "Marital status",
  monthly_expenses: "Monthly expenses",
  income: "Income",
  num_dependents: "Dependents",
};
const missingKeys = Object.keys(missingFields) as (keyof typeof missingFields)[];
export function ExplorationPanel({ data: d }: { data?: Exploration }) {
  if (!d) return <Missing />;
  const base = rate(d);
  return (
    <>
      <Intro training>{`${pct(base)} of loans defaulted. Where did the rate change most?`}</Intro>
      <section className="splitBar">
        <div className="row">
          <strong>
            Default · {number(d.defaults)} ({pct(base)})
          </strong>
          <span>
            Non-default · {number(d.count - d.defaults)} ({pct(1 - base)})
          </span>
        </div>
        <div aria-hidden="true">
          <i style={{ width: pct(base) }} />
        </div>
        <details>
          <summary>Training counts and interval</summary>
          <div className="scroll">
            <table>
              <RateHeader />
              <tbody>
                <RateRow g={d} name="All loans" />
              </tbody>
            </table>
          </div>
        </details>
      </section>
      <div className="rateKey">
        <span>Default rate</span>
        <span>95% Wilson interval</span>
        <span>Training mean · {pct(base)}</span>
        <span>Loan count</span>
      </div>
      <div className="grid">
        <FeatureChart initial="credit_score" data={d} />
        <FeatureChart initial="debt_to_income_pct" data={d} />
      </div>
      <small>
        Choose a feature on either chart. Hover or tap a point to compare groups. D1–D10 are
        deciles. Labeled guides show observed changes between groups.
      </small>
      <section className="card">
        <h2>Missing fields tell different stories</h2>
        <p>
          Missing balances coincided with higher default rates, while missing employment duration
          coincided with lower rates. A single missing-field count hides this difference.
        </p>
        <div className="availability">
          {missingKeys.map((key) => (
            <div
              key={key}
              className={
                key === "account_balance" || key === "years_employed" ? "highlightField" : ""
              }
            >
              <div>
                <h3>{missingFields[key]}</h3>
                <small>{key}</small>
              </div>
              {(["missing", "observed"] as const).map((status) => {
                const g = d[key][status];
                const [lo, hi] = g.wilson95;
                return (
                  <div className="availabilityRow" key={status}>
                    <div className="row">
                      <span>
                        {status === "missing" ? "Missing" : "Observed"}{" "}
                        <small>· {number(g.count)} loans</small>
                      </span>
                      <strong>{pct(rate(g))}</strong>
                    </div>
                    <div className="availabilityTrack" aria-hidden="true">
                      <div className={status} style={{ width: pct(rate(g) / 0.6) }} />
                      <i style={{ left: pct(lo / 0.6), width: pct((hi - lo) / 0.6) }} />
                      <b style={{ left: pct(base / 0.6) }} />
                    </div>
                  </div>
                );
              })}
              <strong className="gapValue">
                {((rate(d[key].missing) - rate(d[key].observed)) * 100).toLocaleString("en-US", {
                  signDisplay: "always",
                  minimumFractionDigits: 2,
                  maximumFractionDigits: 2,
                })}{" "}
                pp
              </strong>
            </div>
          ))}
        </div>
        <small>
          Default rate (0–60%) · Difference in percentage points (missing minus observed). Whiskers
          show 95% Wilson intervals. The dashed line marks the training mean ({pct(base)}).
        </small>
        <details>
          <summary>View missing field counts and intervals</summary>
          <div className="scroll">
            <table>
              <RateHeader />
              <tbody>
                {missingKeys.flatMap((k) =>
                  (["missing", "observed"] as const).map((status) => (
                    <RateRow
                      key={k + status}
                      name={`${missingFields[k]} · ${status}`}
                      g={d[k][status]}
                    />
                  )),
                )}
              </tbody>
            </table>
          </div>
        </details>
      </section>
    </>
  );
}

export function FeaturesPanel({ data }: { data: Research }) {
  const pairs = data.comparison.map((r) => ({
    name: String(r.Model),
    raw: Number(r["Original Test Accuracy"]),
    after: Number(r["Test Accuracy (opt)"]),
    extra: r["Extra correct on holdout"],
  }));
  const best = pairs.find((r) => r.name === mlp);
  if (!best || pairs.length !== 5) return <Missing />;
  const gain = (a: number, b: number) =>
    `${b >= a ? "+" : ""}${((b - a) * 100).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 3 })}`;
  const position = (n: number) => pct((n - 0.82) / 0.07);
  return (
    <>
      <Intro>{`MLP accuracy rose from ${pct(best.raw)} to ${pct(best.after)}, adding ${best.extra} correct predictions.`}</Intro>
      <div className="pipeline">
        {[
          [
            "8 inputs",
            "Loan amount, term, credit score, debt-to-income, employment duration, previous loans, annual income and balance.",
          ],
          [
            "7 measurements",
            "Group score by tens, debt ratio by five percentage points and employment by full years. Keep term and prior loans. Divide principal by income and balance.",
          ],
          [
            "19 features",
            "14 cutoff flags, 3 flags for missing employment or unavailable ratios, and 2 counters for severe tiers and total risk points.",
          ],
        ].map(([title, description]) => (
          <div className="card" key={title}>
            <h2>{title}</h2>
            <p>{description}</p>
          </div>
        ))}
      </div>
      <CreditTransform />
      <section className="card">
        <h2>Accuracy with engineered features</h2>
        <p>
          Two thresholds per measurement were learned inside each training fold using shallow
          LightGBM trees. Validation labels stayed outside that process.
        </p>
        <div className="scroll">
          <table className="gains">
            <thead>
              <tr>
                <th>Classifier</th>
                <th>○ Original</th>
                <th className="axis">
                  <div className="row">
                    <span>82%</span>
                    <span>89%</span>
                  </div>
                </th>
                <th>● Engineered</th>
                <th>Change (pp)</th>
                <th>Extra correct</th>
              </tr>
            </thead>
            <tbody>
              {pairs.map((r) => (
                <tr key={r.name} className={r.name === mlp ? "peach" : ""}>
                  <th scope="row">{r.name}</th>
                  <td>{pct(r.raw)}</td>
                  <td>
                    <div className="dotline" aria-hidden="true">
                      <i style={{ left: position(r.raw), right: pct((0.89 - r.after) / 0.07) }} />
                    </div>
                  </td>
                  <td>{pct(r.after)}</td>
                  <td>{gain(r.raw, r.after)}</td>
                  <td>{r.extra}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          All five models improved. The MLP gained {gain(best.raw, best.after)} percentage points,
          the largest increase among these pairs.
        </p>
      </section>
    </>
  );
}
const metrics: Record<Metric, string> = {
  accuracy: "Accuracy",
  f1: "F1",
  roc_auc: "ROC-AUC",
  pr_auc: "PR-AUC",
};
const columns = Object.keys(metrics) as Metric[];
type Order = { key: Metric; desc: boolean };
export function BenchmarkPanel({
  data,
  sort: { key, desc },
  change,
}: {
  data: Research;
  sort: Order;
  change: (s: Order) => void;
}) {
  const sorted = [...data.models].sort((a, b) => (a[key] - b[key]) * (desc ? -1 : 1));
  return (
    <>
      <Intro>
        The MLP led on accuracy, F1 and ROC-AUC. LightGBM had the highest average precision.
      </Intro>
      <Ranking
        models={sorted}
        metric={key}
        metrics={metrics}
        select={(metric) => change({ key: metric, desc: true })}
      />
      <div className="scroll">
        <table className="leaderboard">
          <thead>
            <tr>
              <th>Classifier</th>
              {columns.map((k) => (
                <th key={k} aria-sort={key === k ? (desc ? "descending" : "ascending") : "none"}>
                  <button
                    type="button"
                    onClick={() => change({ key: k, desc: key !== k || !desc })}
                  >
                    {metrics[k]} {key === k ? (desc ? "↓" : "↑") : "↕"}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sorted.map((m) => (
              <tr key={m.name} className={m.name === mlp ? "peach" : ""}>
                <th scope="row">
                  {m.name}
                  {m.name === mlp && <small>Selected</small>}
                </th>
                {columns.map((k) => (
                  <td key={k}>
                    {m[k] === Math.max(...data.models.map((r) => r[k])) && <small>Leader</small>}
                    {k === "accuracy" ? pct(m[k]) : m[k].toFixed(4)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid">
        <section className="card">
          <h2>Why the MLP?</h2>
          <p>
            Five stratified folds kept the class mix consistent. Each model used the threshold that
            maximized accuracy on out-of-fold predictions. The two-unit MLP led with 87.64%
            out-of-fold accuracy.
          </p>
        </section>
        <section className="card">
          <h2>Where LightGBM led</h2>
          <p>
            PR-AUC here uses average precision. LightGBM scored 0.8188 versus 0.8146 for the MLP
            across recall levels. At their selected thresholds the MLP classified more loans
            correctly.
          </p>
        </section>
      </div>
    </>
  );
}

function CurveChart({ data, kind }: { data: Evaluation; kind: "roc" | "pr" }) {
  const [open, toggle] = useState(false);
  const roc = kind === "roc";
  const x = roc ? "False positive rate" : "Recall";
  const y = roc ? "True positive rate" : "Precision";
  const series = [data.curves.neural_network, data.curves.random_forest];
  const names = ["MLP", "Random Forest"];
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <section className="card curves">
      <h3>{roc ? "ROC curve" : "Precision–recall curve"}</h3>
      <small>{roc ? "ROC-AUC" : "Average precision"}</small>
      <div className="legend">
        {series.map((s, i) => (
          <span key={names[i]}>
            {names[i]} {(roc ? s.roc_auc : s.pr_auc).toFixed(4)}
          </span>
        ))}
      </div>
      <svg viewBox="-18 0 438 286" aria-hidden="true">
        {ticks.map((t) => (
          <g key={t}>
            <path d={`M55 ${240 - 224 * t}h344 M${55 + 344 * t} 16v224`} stroke="#e4e4e5" />
            <text x={46} y={245 - 224 * t} textAnchor="end">
              {t}
            </text>
            <text x={55 + 344 * t} y="258" textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
        <text x="227" y="282" textAnchor="middle">
          {x}
        </text>
        <text transform="translate(-4 128) rotate(-90)" textAnchor="middle">
          {y}
        </text>
        {roc && <path d="M55 240L399 16" stroke="#999" strokeDasharray="2 5" />}
        {series.map((s, i) => (
          <polyline
            key={names[i]}
            points={s[kind].map(([a, b]) => `${55 + 344 * a},${240 - 224 * b}`).join(" ")}
            fill="none"
            stroke={i ? "#aa6238" : "#17191c"}
            strokeWidth={2.4}
            strokeDasharray={i ? "7 4" : undefined}
          />
        ))}
      </svg>
      <details onToggle={(e) => toggle(e.currentTarget.open)}>
        <summary>View plotted coordinates</summary>
        {open && (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>{x}</th>
                  <th>{y}</th>
                </tr>
              </thead>
              <tbody>
                {series.flatMap((s, i) =>
                  s[kind].map(([a, b]) => (
                    <tr key={`${names[i]}-${a}-${b}`}>
                      <th scope="row">{names[i]}</th>
                      <td>{a}</td>
                      <td>{b}</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
        )}
      </details>
    </section>
  );
}

export function EvaluationPanel({ data: d }: { data?: Evaluation }) {
  if (!d) return <Missing />;
  return (
    <>
      <Intro>{`At a threshold of ${d.threshold.toFixed(2)}, the MLP missed ${d.fn} defaults and raised ${d.fp} false alarms.`}</Intro>
      <div className="grid">
        <section className="card">
          <h3>Confusion matrix · MLP</h3>
          <table className="matrix">
            <thead>
              <tr>
                <th rowSpan={2}>Actual ↓</th>
                <th colSpan={2}>Predicted →</th>
              </tr>
              <tr>
                <th>Non-default</th>
                <th>Default</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Non-default</th>
                <td>
                  {number(d.tn)}
                  <small>True negatives</small>
                </td>
                <td className="peach">
                  {d.fp}
                  <small>False positives</small>
                </td>
              </tr>
              <tr>
                <th scope="row">Default</th>
                <td className="peach">
                  {d.fn}
                  <small>False negatives</small>
                </td>
                <td>
                  {number(d.tp)}
                  <small>True positives</small>
                </td>
              </tr>
            </tbody>
          </table>
        </section>
        <section className="card">
          <h2>Precision · {pct(d.precision)}</h2>
          <p>
            Of {number(d.tp + d.fp)} loans predicted to default, {number(d.tp)} actually defaulted.
          </p>
          <hr />
          <h2>Recall · {pct(d.recall)}</h2>
          <p>
            The MLP identified {number(d.tp)} of the {number(d.tp + d.fn)} actual defaults.
          </p>
        </section>
      </div>
      <div className="grid">
        <CurveChart data={d} kind="roc" />
        <CurveChart data={d} kind="pr" />
      </div>
      <small>
        Curves use holdout predictions across thresholds. The Random Forest uses {d.forest_trees}{" "}
        trees from notebook 3c to reproduce the saved metrics. The report lists 500.
      </small>
      <Importance />
      <section className="card">
        <h2>Errors by total risk points</h2>
        <div className="scroll">
          <table className="errorsByBand">
            <thead>
              <tr>
                <th>Points</th>
                <th>Loans</th>
                <th>False alarms (FP)</th>
                <th>Missed defaults (FN)</th>
              </tr>
            </thead>
            <tbody>
              {d.bands.map((b) => (
                <tr key={b.band}>
                  <th scope="row">{b.band}</th>
                  <td>{number(b.count)}</td>
                  <td>{b.fp}</td>
                  <td>{b.fn}</td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <th>Total</th>
                <td>{number(d.count)}</td>
                <td>{d.fp}</td>
                <td>{d.fn}</td>
              </tr>
            </tfoot>
          </table>
        </div>
        <p>
          At 0–5 points, {d.bands[0].fn} loans defaulted despite a non-default prediction. At 8–14
          points, {d.bands[2].fp} loans predicted to default did not. The middle band had a mix of
          both errors.
        </p>
      </section>
    </>
  );
}
