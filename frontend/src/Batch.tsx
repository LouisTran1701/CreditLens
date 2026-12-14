import { Dropdown } from "./Dropdown";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Download, FileSpreadsheet } from "lucide-react";
import { exportCSV, template, type Row } from "./csv";
import {
  fields,
  keys,
  label,
  number,
  pct,
  precise,
  riskTone,
  score,
  values,
  type Result,
} from "./model";
import { applicant, sampleResults, initialFilters, type Session } from "./session";
import { Metadata } from "./Simulator";

function Summary({ rows, result }: { rows: Row[]; result: Result }) {
  const { results, threshold } = result;
  const count = rows.length;
  const bins = Array<number>(10).fill(0);
  let total = 0,
    defaults = 0,
    amount = 0;
  results.forEach(({ score, label }, i) => {
    bins[Math.min(9, Math.floor(score * 10))]++;
    total += score;
    defaults += label;
    amount += Number(rows[i].input.loan_amount);
  });
  return (
    <>
      <div className="row">
        <h2>All loans</h2>
        <Metadata meta={result} />
      </div>
      <div className="stats">
        {Object.entries({
          "Total loans": number(count),
          "Mean score": pct(total / count),
          "Predicted default": number(defaults),
          "Total principal": amount.toLocaleString("en-US", { maximumFractionDigits: 2 }),
        }).map(([key, value]) => (
          <div key={key} className="card">
            <small>{key}</small>
            <h2 data-risk={key === "Mean score" ? riskTone(total / count, threshold) : undefined}>
              {value}
            </h2>
          </div>
        ))}
      </div>
      <div className="grid">
        <section className="card">
          <h2>Score distribution</h2>
          <small>Loan count by score (%) · Dashed threshold {pct(threshold)}</small>
          <div className="hist">
            {bins.map((n, i) => (
              <div key={String(i * 10)}>
                <strong>{n}</strong>
                <i style={{ height: `${(100 * n) / Math.max(...bins)}px` }} />
                <small>{10 * i}</small>
              </div>
            ))}
            <b style={{ left: pct(threshold) }} />
          </div>
          <details>
            <summary>View bin counts</summary>
            {bins.map((v, i) => (
              <div key={String(i * 10)}>
                {i * 10}–{i * 10 + 10}% · {v} loans
              </div>
            ))}
          </details>
        </section>
        <section className="card">
          <h2>Class breakdown</h2>
          {[count - defaults, defaults].map((n, i) => (
            <div key={label(i)}>
              <p>
                {label(i)} · {number(n)} ({pct(n / count)})
              </p>
              <div className="scale">
                <div style={{ width: pct(n / count) }} />
              </div>
            </div>
          ))}
        </section>
      </div>
    </>
  );
}
function download(rows: Row[], result: Result) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([exportCSV(rows, result)], { type: "text/csv;charset=utf-8" }),
  );
  a.download = "creditlens.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function Results({ s, rows, result }: { s: Session; rows: Row[]; result: Result }) {
  const { filters: f, setFilters } = s;
  const filtered = rows
    .map((row, i) => ({ ...row, ...result.results[i], i }))
    .filter(
      (r) =>
        r.id.toLowerCase().includes(f.query.toLowerCase()) &&
        (!f.label || String(r.label) === f.label),
    );
  if (f.order) filtered.sort((a, b) => (a.score - b.score) * f.order);
  return (
    <>
      <Summary rows={rows} result={result} />
      <div className="row">
        <h2>Applications</h2>
        <button className="primary" type="button" onClick={() => download(rows, result)}>
          <Download /> Export all rows
        </button>
      </div>
      <div className="actions">
        <input
          type="search"
          aria-label="Search ID"
          placeholder="Search ID"
          value={f.query}
          onChange={(e) => setFilters({ ...f, page: 0, query: e.target.value })}
        />
        <Dropdown
          label="Class"
          value={f.label || "all"}
          onChange={(value) => setFilters({ ...f, page: 0, label: value === "all" ? "" : value })}
          options={[
            { value: "all", text: "All classes" },
            { value: "1", text: label(1) },
            { value: "0", text: label(0) },
          ]}
        />
        <button type="button" onClick={() => setFilters(initialFilters)}>
          Clear filters
        </button>
      </div>
      <div className="scroll">
        <table className="loans">
          <thead>
            <tr>
              <th>ID &amp; details</th>
              <th aria-sort={f.order === 1 ? "ascending" : f.order ? "descending" : "none"}>
                <button
                  type="button"
                  onClick={() => setFilters({ ...f, page: 0, order: f.order === -1 ? 1 : -1 })}
                >
                  Score {f.order === 1 ? "↑" : f.order ? "↓" : "↕"}
                </button>
              </th>
              <th>Class</th>
              <th>Explore</th>
            </tr>
          </thead>
          <tbody>
            {filtered.slice(f.page * 10, f.page * 10 + 10).map((r) => {
              const loan = applicant(
                r.input,
                -1,
                result.precomputed ? result.results[r.i] : undefined,
              );
              return (
                <tr key={r.i}>
                  <td>
                    <details>
                      <summary>{r.id}</summary>
                      {keys.map((k) => (
                        <div key={k}>
                          {fields[k][0]} · {number(values(r.input)[k])}
                        </div>
                      ))}
                    </details>
                  </td>
                  <td>
                    <span className="scoreChip" data-risk={riskTone(r.score, result.threshold)}>
                      {precise(r.score * 100, result.threshold * 100)}%
                    </span>
                  </td>
                  <td>{label(r.label)}</td>
                  <td>
                    <Link to="/simulator" onClick={() => s.inspect(loan)}>
                      Inspect
                    </Link>{" "}
                    <Link to="/what-if" onClick={() => s.explore(loan)}>
                      What-if
                    </Link>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="row">
        <span>
          {filtered.length
            ? `${filtered.length} matches · Page ${f.page + 1} of ${Math.ceil(filtered.length / 10)}`
            : "No matches"}
        </span>
        <div>
          <button
            type="button"
            disabled={!f.page}
            onClick={() => setFilters({ ...f, page: f.page - 1 })}
          >
            Previous
          </button>
          <button
            type="button"
            disabled={(f.page + 1) * 10 >= filtered.length}
            onClick={() => setFilters({ ...f, page: f.page + 1 })}
          >
            Next
          </button>
        </div>
      </div>
    </>
  );
}

export function Batch({ s }: { s: Session }) {
  const input = useRef<HTMLInputElement>(null);
  const alert = useRef<HTMLDivElement>(null);
  const { upload, batch, file, load } = s;
  const data = upload.data;
  const [drag, setDrag] = useState(false);
  const [fileError, setFileError] = useState("");
  const status = useRef<HTMLDivElement>(null);
  const submitting = useRef(false);
  useEffect(() => {
    if (batch.busy) submitting.current = true;
    else if (submitting.current && batch.data) {
      status.current?.focus();
      status.current?.scrollIntoView({ block: "start" });
      submitting.current = false;
    }
  }, [batch.busy, batch.data]);
  const [limit, setLimit] = useState(20);
  const failure = fileError || upload.failure || batch.failure;
  useEffect(() => {
    if (failure || data?.issues.length) alert.current?.focus();
  }, [failure, data]);
  function choose(files: FileList | null) {
    if (!files?.length) return;
    if (files.length !== 1 || !files[0].name.match(/\.csv$/i)) {
      setFileError("Choose one .csv file.");
      upload.clear();
      batch.clear();
      return;
    }
    setFileError("");
    load(files[0]);
  }
  return (
    <div className="stack">
      <div>
        <h1>
          Batch <em>prediction</em>
        </h1>
        <p>Review a portfolio of fictional loans before scoring.</p>
      </div>
      <section
        aria-label="CSV import"
        className={`card drop ${drag ? "peach" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          choose(e.dataTransfer.files);
        }}
      >
        <FileSpreadsheet />
        <h2>
          <button className="chooseCsv" type="button" onClick={() => input.current?.click()}>
            {data ? "Choose another CSV" : "Click to upload or drop a CSV here"}
          </button>
        </h2>
        {data && <strong>{file?.name || "Sample portfolio"}</strong>}
        <p>Synthetic inputs only. Use one currency and 1–5,000 rows.</p>
        <input
          hidden
          type="file"
          accept=".csv"
          ref={input}
          onChange={(e) => {
            choose(e.target.files);
            e.target.value = "";
          }}
        />
      </section>
      <div className="actions sampleActions">
        <button
          type="button"
          className="primary"
          disabled={upload.busy}
          onClick={() => {
            setFileError("");
            load(null);
          }}
        >
          <FileSpreadsheet /> Try sample dataset
        </button>
        <a download="template.csv" href={template}>
          Download template
        </a>
      </div>
      <div role="status" ref={status} tabIndex={-1}>
        {upload.busy
          ? "Checking file…"
          : batch.busy
            ? s.service.state === "starting"
              ? "Starting prediction service… Scoring will start automatically in about a minute."
              : "Scoring loans…"
            : batch.data
              ? `${batch.data.results.length} loans scored`
              : data
                ? `${data.rows.length} rows · ${data.rows.length - data.invalid} valid · ${data.invalid} invalid`
                : ""}
      </div>
      {(failure || !!data?.issues.length) && (
        <div className="card error" tabIndex={-1} ref={alert} role="alert">
          ⚠ {failure || "Correct these cells and upload again. Row numbers include the header."}
          {upload.failure && (
            <button type="button" onClick={() => load(file)}>
              Retry
            </button>
          )}
          {data?.issues.slice(0, limit).map((msg) => (
            <div key={msg}>{msg}</div>
          ))}
          {data && limit < data.issues.length && (
            <button type="button" onClick={() => setLimit(limit + 50)}>
              Show more errors
            </button>
          )}
        </div>
      )}
      {data &&
        (batch.data ? (
          <Results s={s} rows={data.rows} result={batch.data} />
        ) : (
          <>
            <div>
              <h2>Preview</h2>
              <p>
                First {Math.min(data.rows.length, 10)} rows · Only the eight model fields will be
                sent.
              </p>
              {!!data.extra.length && <p>Ignored columns · {data.extra.join(", ")}</p>}
              <p>Missing values</p>
              <div className="tags">
                {keys.map((k) => (
                  <small key={k}>
                    {fields[k][0]} · {data.missing[k]}
                  </small>
                ))}
              </div>
            </div>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    {keys.map((k) => (
                      <th key={k}>{fields[k][0]}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.rows.slice(0, 10).map((r) => (
                    <tr key={r.line}>
                      <td>{r.id}</td>
                      {keys.map((k) => (
                        <td key={k}>{r.input[k] || "Unknown"}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <button
              type="button"
              className="primary"
              disabled={!!data.issues.length || batch.busy}
              onClick={() =>
                batch.run((signal) =>
                  file
                    ? score(
                        data.rows.map((r) => values(r.input)),
                        signal,
                        s.service.warm,
                        false,
                      )
                    : sampleResults(),
                )
              }
            >
              {batch.busy ? "Scoring…" : batch.failure ? "Retry" : "Run batch prediction"}
            </button>
          </>
        ))}
    </div>
  );
}
