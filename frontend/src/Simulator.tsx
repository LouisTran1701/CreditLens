import { Dropdown } from "./Dropdown";
import { useState } from "react";
import { ArrowRight, ChartNoAxesColumn, Plus, Minus, LockKeyhole } from "lucide-react";
import { Link } from "react-router-dom";
import {
  delta,
  changeText,
  riskTone,
  error,
  fields,
  keys,
  label,
  number,
  optional,
  parse,
  pct,
  precise,
  type Result,
  values,
  type Key,
  type Loan,
  type Prediction,
} from "./model";
import { runExamples, applicant, preset, type Session } from "./session";

type Person = Session["a"];
function Editor({
  person,
  title,
  update,
  what = false,
  action,
}: {
  person: Person;
  title: string;
  update: (p: Person) => void;
  what?: boolean;
  action?: React.ReactNode;
}) {
  const { input, original, index } = person;
  return (
    <section className={what ? "editor card editing" : "editor card"}>
      <div className="row">
        <h2>{title}</h2>
        <div className="editorActions">
          <Dropdown
            label={`${title} preset`}
            value={String(index)}
            onChange={(value) => update(preset(Number(value)))}
            options={[
              ...(index === -1 ? [{ value: "-1", text: "Selected loan" }] : []),
              ...[0, 1, 2].map((i) => ({ value: String(i), text: `Example 0${i + 1}` })),
            ]}
          />
          {action}
        </div>
      </div>
      {what && (
        <div className="scenario heads">
          <span>
            <LockKeyhole /> Original
          </span>
          <ArrowRight aria-hidden="true" />
          <span>Scenario · editable</span>
        </div>
      )}
      {["Loan terms", "Credit history", "Finances"].map((group, i) => (
        <fieldset key={group}>
          <legend>{group}</legend>
          <div className={what ? "scenarioRows" : "grid"}>
            {keys.slice(i * 2, i === 2 ? 8 : i * 2 + 2).map((k) => {
              const [name, unit] = fields[k];
              const id = title.replaceAll(" ", "") + k;
              const msg = error(k, input[k]);
              const changed = what && parse(original[k]) !== parse(input[k]);
              return (
                <div key={k} className={changed ? "modified" : ""}>
                  <label htmlFor={id}>
                    {name}{" "}
                    {optional.has(k) ? (
                      <small>Optional</small>
                    ) : (
                      <span aria-hidden="true" className="requiredMark">
                        *
                      </span>
                    )}{" "}
                    {changed && <strong>Changed</strong>}
                  </label>
                  <div className={what ? "scenario" : ""}>
                    {what && (
                      <>
                        <span className="originalValue">
                          <small>Original </small>
                          {number(parse(original[k]))}
                        </span>
                        <ArrowRight aria-hidden="true" />
                      </>
                    )}
                    <div className="field">
                      <input
                        id={id}
                        inputMode="decimal"
                        autoComplete="off"
                        aria-required={!optional.has(k)}
                        placeholder="Unknown"
                        aria-invalid={!!msg}
                        aria-describedby={`${id}hint`}
                        value={input[k]}
                        onChange={(e) =>
                          update({ ...person, input: { ...input, [k]: e.target.value } })
                        }
                      />
                      <small>{unit}</small>
                    </div>
                  </div>
                  <div id={`${id}hint`}>
                    {k === "debt_to_income_pct" && <small>Enter 35 for 35%</small>}
                    {msg && <div className="error">⚠ {msg}</div>}
                  </div>
                </div>
              );
            })}
          </div>
        </fieldset>
      ))}
    </section>
  );
}

function describe(id: string) {
  const [name, cut] = id
    .replace(/^risk_/, "")
    .replace(/_missing$/, "")
    .split("_above_");
  const names: Record<string, string> = {
    credit_score: "Credit score in tens",
    debt_to_income_pct: "Debt-to-income in five-point groups",
    loan_to_income: "Loan divided by income × 10",
    loan_to_balance: "Loan divided by balance × 2",
    years_employed: "Full years employed",
    num_prev_loans: "Previous loans",
    loan_duration_months: "Loan term in months",
  };
  return names[name] + (cut ? ` exceeds ${cut}` : " is unavailable");
}
function Indicators({ data }: { data: Prediction }) {
  return (
    <details>
      <summary>View indicators ({data.indicators?.length})</summary>
      <small>
        These flags describe grouped model inputs. They do not measure causes or individual
        contributions.
      </small>
      <ul>
        {data.indicators?.map((id) => (
          <li key={id}>{describe(id)}</li>
        ))}
      </ul>
    </details>
  );
}
function source(meta: Result) {
  return meta.precomputed ? "Precomputed example" : "Live prediction";
}
export function Metadata({ meta }: { meta: Result }) {
  return (
    <small>
      MLP · Threshold {pct(meta.threshold)} · {source(meta)}
    </small>
  );
}
function ScoreCard({
  data,
  meta,
  title,
  open,
}: {
  data: Prediction;
  meta: Result;
  title: string;
  open: () => void;
}) {
  return (
    <section className="card riskCard">
      <div className="row riskHeading">
        <h2>{title}</h2>
        <small>{source(meta)}</small>
      </div>
      <div className="row riskValue">
        <div className="big" data-risk={riskTone(data.score, meta.threshold)}>
          {precise(data.score * 100, meta.threshold * 100)}%
        </div>
        <strong>{label(data.label)}</strong>
      </div>
      <div className="scale">
        <div style={{ width: pct(data.score) }} />
        <i style={{ left: pct(meta.threshold) }}>
          <strong>Threshold {pct(meta.threshold)}</strong>
        </i>
      </div>
      <div className="row">
        <small>0%</small>

        <small>100%</small>
      </div>
      <small className="riskHint">
        Scores within 5 percentage points of the threshold appear in yellow.
      </small>
      <div className="row missingInputs">
        <span>Missing inputs</span>
        <strong>{data.missing.map((k) => fields[k][0]).join(", ") || "None"}</strong>
      </div>
      <Indicators data={data} />
      <Link className="btn" to="/what-if" onClick={open}>
        What-if scenario <ArrowRight />
      </Link>
    </section>
  );
}
const explanations: Record<Key | "risk", string> = {
  risk: "The model’s estimated chance of default for this example.",
  credit_score: "Higher scores indicate stronger credit history in this dataset.",
  debt_to_income_pct: "How much of income goes toward debt payments.",
  loan_amount: "The principal requested, in the same currency as income.",
  loan_duration_months: "How many months the borrower has to repay the loan.",
  num_prev_loans: "Number of loans before this application.",
  years_employed: "Time employed, in years.",
  income: "Annual income, in the same currency as the loan.",
  account_balance: "Available balance, in the same currency as the loan.",
};
function comparisonValue(key: Key | "risk", a: number, b: number) {
  return key === "risk" || key === "debt_to_income_pct" ? Math.min(a, b) : Math.max(a, b);
}
function HeadToHead({
  loans,
  scores,
  threshold,
}: {
  loans: Loan[];
  scores: Prediction[];
  threshold: number;
}) {
  const [active, setActive] = useState<Key | "risk">("risk");
  return (
    <section className="card">
      <h2>Side by side</h2>
      <div className="compareLayout">
        <table className="duel">
          <thead>
            <tr>
              <th scope="col">Metric</th>
              <th scope="col">Applicant A</th>
              <th scope="col">Applicant B</th>
            </tr>
          </thead>
          <tbody>
            {(["risk", ...keys] as const).map((k) => {
              const [a, b] = k === "risk" ? scores.map((p) => p.score) : loans.map((l) => l[k]);
              const both = a !== null && b !== null;
              const lead = both && a !== b ? comparisonValue(k, a, b) : null;
              function cell(n: number | null, other: number | null) {
                return (
                  <td>
                    <span
                      className={lead !== null && n === lead ? "lead" : undefined}
                      data-risk={k === "risk" && n !== null ? riskTone(n, threshold) : undefined}
                    >
                      {k === "risk" && n !== null && other !== null
                        ? `${precise(100 * n, 100 * other)}%`
                        : number(n) + (k === "debt_to_income_pct" && n !== null ? "%" : "")}
                    </span>
                  </td>
                );
              }
              return (
                <tr
                  key={k}
                  onPointerEnter={() => setActive(k)}
                  className={k === active ? "currentMetric" : ""}
                >
                  <th scope="row">
                    <button
                      type="button"
                      onClick={() => setActive(k)}
                      onFocus={() => setActive(k)}
                      aria-pressed={active === k}
                      aria-describedby="metricExplanation"
                    >
                      {k === "risk" ? "Risk score" : fields[k][0]}
                    </button>
                    {both && a === b && <span className="srOnly">Equal</span>}
                  </th>
                  {cell(a, b)}
                  {cell(b, a)}
                </tr>
              );
            })}
          </tbody>
        </table>
        <aside id="metricExplanation" aria-live="polite">
          <small>Metric guide</small>
          <h3>{active === "risk" ? "Risk score" : fields[active][0]}</h3>
          <p>{explanations[active]}</p>
          <strong>{comparisonNote(active, loans, scores)}</strong>
        </aside>
      </div>
    </section>
  );
}
function comparisonNote(key: Key | "risk", loans: Loan[], scores: Prediction[]) {
  const [a, b] = key === "risk" ? scores.map((p) => p.score) : loans.map((l) => l[key]);
  if (a === null || b === null) return "A missing value prevents comparison.";
  if (a === b) return "Equal values for both applicants.";
  const who = a === comparisonValue(key, a, b) ? "A" : "B";
  if (key === "risk") return `Applicant ${who} has the lower estimated risk.`;
  if (key === "debt_to_income_pct") return `Applicant ${who} has the lower debt burden.`;
  if (key === "credit_score") return `Applicant ${who} has the higher credit score.`;
  return `Applicant ${who} has the higher value.`;
}
function Changes({ results: [a, b], meta }: { results: Prediction[]; meta: Result }) {
  const diff = delta(a.score, b.score);
  const changes = [...new Set([...(a.indicators ?? []), ...(b.indicators ?? [])])].filter(
    (x) => a.indicators?.includes(x) !== b.indicators?.includes(x),
  );
  return (
    <section className="card changes">
      <h2>Score difference</h2>
      <div className="big">{changeText(diff)}</div>
      <small>Scenario minus original in percentage points</small>
      {diff !== 0 && Math.abs(diff) < 0.005 && (
        <p>
          The difference is less than 0.005 percentage points.
          {a.label !== b.label ? " The prediction crossed the threshold." : ""}
        </p>
      )}
      <div className="pair">
        {[a, b].map((p, i) => (
          <div key={i ? "scenario" : "original"}>
            <strong>{i ? "Scenario" : "Original"}</strong>
            <h2 data-risk={riskTone(p.score, meta.threshold)}>
              {precise(p.score * 100, (i ? a : b).score * 100, meta.threshold * 100)}%
            </h2>
            {label(p.label)}
          </div>
        ))}
      </div>
      <Metadata meta={meta} />
      {!diff && (
        <p>Inputs can fall into the same model group, so an edit may leave the score unchanged.</p>
      )}
      <hr />
      <h3>Indicator changes</h3>
      {changes.length ? (
        <ul>
          {changes.map((x) => (
            <li key={x}>
              {b.indicators?.includes(x) ? "Added" : "Removed"} · {describe(x)}
            </li>
          ))}
        </ul>
      ) : (
        <p>No flags changed.</p>
      )}
    </section>
  );
}

function InputChanges({ person }: { person: Person }) {
  const changed = keys.filter((k) => parse(person.original[k]) !== parse(person.input[k]));
  if (!changed.length) return null;
  return (
    <section className="card inputChanges">
      <h3>Changed inputs ({changed.length})</h3>
      {changed.map((k) => (
        <div key={k}>
          <small>{fields[k][0]}</small>
          <div className="scenario">
            <strong>{number(parse(person.original[k]))}</strong>
            <ArrowRight />
            <strong>
              {error(k, person.input[k]) ? "Check input" : number(parse(person.input[k]))}
            </strong>
          </div>
        </div>
      ))}
    </section>
  );
}
export function Simulator({ s, what = false }: { s: Session; what?: boolean }) {
  const starting = s.service.state === "starting";
  const task = what ? s.change : s.simulation;
  const pair = !what && s.pair;
  const first = what ? s.scenario : s.a;
  const result = task.data;
  const loans = what
    ? [values(first.original), values(first.input)]
    : pair
      ? [values(first.input), values(s.b.input)]
      : [values(first.input)];
  const clear = () => task.clear(!!(task.edited || result || task.busy));
  function reset() {
    clear();
    const restore = (p: Person) => ({ ...p, input: p.original });
    if (what) s.setScenario(restore(first));
    else {
      s.setA(restore(first));
      if (pair) s.setB(restore(s.b));
    }
  }
  return (
    <>
      <div className="row intro">
        <div>
          <h1>
            {what ? (
              <>
                What-if <em>scenario</em>
              </>
            ) : (
              <>
                Loan risk <em>simulator</em>
              </>
            )}
          </h1>
          <p>
            {what
              ? "Edit a copy of the loan to see how the model responds."
              : "Enter fictional details using one currency for all amounts."}
          </p>
        </div>
      </div>
      <form
        autoComplete="off"
        data-simulator={!what || undefined}
        className={pair ? "stack" : "grid workspace"}
        onSubmit={(e) => {
          e.preventDefault();
          const bad = e.currentTarget.querySelector<HTMLInputElement>("[aria-invalid=true]");
          if (bad) {
            bad.focus();
            return;
          }
          task.run((signal) =>
            runExamples(
              what ? [first, first] : pair ? [first, s.b] : [first],
              loans,
              signal,
              s.service.warm,
            ),
          );
        }}
      >
        <div>
          <div className={pair ? "grid" : ""}>
            <Editor
              what={what}
              person={first}
              title={what ? "Loan comparison" : "Applicant A"}
              update={(p) => {
                clear();
                if (what) s.setScenario(p);
                else s.setA(p);
              }}
            />
            {pair && (
              <Editor
                person={s.b}
                title="Applicant B"
                action={
                  <button
                    className="removeApplicant"
                    type="button"
                    aria-label="Remove applicant B"
                    title="Remove applicant B"
                    onClick={() => {
                      task.clear();
                      s.setPair(false);
                      s.setB(preset(1));
                    }}
                  >
                    <Minus />
                  </button>
                }
                update={(p) => {
                  clear();
                  s.setB(p);
                }}
              />
            )}
          </div>
          <div className="actions">
            <button className="primary" type="submit" aria-disabled={!!task.busy}>
              {task.busy
                ? starting
                  ? "Waiting for model…"
                  : "Scoring…"
                : task.failure
                  ? "Retry"
                  : pair || what
                    ? "Run comparison"
                    : "Run prediction"}{" "}
              <ArrowRight />
            </button>
            <button type="button" onClick={reset}>
              Reset
            </button>
            <small>Synthetic inputs only</small>
          </div>
        </div>
        <div aria-live="polite" className="stack">
          {!what && !pair && (
            <button
              className="addApplicant"
              type="button"
              onClick={() => {
                task.clear();
                s.setPair(true);
              }}
            >
              <Plus />
              Add other applicant to compare
            </button>
          )}
          {what && <InputChanges person={first} />}
          {result ? (
            what ? (
              <Changes results={result.results} meta={result} />
            ) : (
              <>
                <div className={pair ? "grid" : ""}>
                  {result.results.map((p, i) => (
                    <ScoreCard
                      key={i ? "B" : "A"}
                      data={p}
                      meta={result}
                      title={pair ? `Applicant ${i ? "B" : "A"}` : "Estimated risk score"}
                      open={() =>
                        s.explore(
                          applicant((i ? s.b : s.a).input, -1, result.precomputed ? p : undefined),
                        )
                      }
                    />
                  ))}
                </div>
                {pair && (
                  <HeadToHead threshold={result.threshold} loans={loans} scores={result.results} />
                )}
              </>
            )
          ) : (
            <div className="card placeholder">
              <ChartNoAxesColumn />
              <h2>
                {task.busy
                  ? starting
                    ? "Starting prediction service…"
                    : "Scoring…"
                  : task.failure
                    ? "Unable to score"
                    : task.edited
                      ? "Inputs changed. Run again to update."
                      : what || pair
                        ? "Comparison"
                        : "Risk assessment"}
              </h2>
              <p className={task.failure ? "error" : ""}>
                {task.busy &&
                  starting &&
                  "The first live prediction can take about a minute. Your request will run automatically."}
                {task.failure ||
                  (!task.busy &&
                    !task.edited &&
                    "Run the model to see estimated scores and indicators here.")}
              </p>
            </div>
          )}
        </div>
      </form>
    </>
  );
}
