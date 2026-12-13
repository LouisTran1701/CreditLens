import { useEffect, useEffectEvent, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { ArrowDownRight, ArrowRight, ArrowUpRight, Layers, Menu, ScanLine, X } from "lucide-react";
import {
  github,
  number,
  pct,
  useTask,
  presets,
  score,
  riskTone,
  delta,
  type Result,
} from "./model";
import { preset, useSession, type Session } from "./session";
import { Insights } from "./Insights";
import { Simulator } from "./Simulator";
import { Batch } from "./Batch";
import { Welcome } from "./Welcome";
import "./style.css";
import "./experience.css";

function Navigation() {
  const location = useLocation();
  const [open, setOpen] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (location.key) setOpen(false);
    window.scrollTo(0, 0);
  }, [location.key]);
  useEffect(() => {
    function closeMenu(e: KeyboardEvent) {
      if (e.key === "Escape" && open) {
        setOpen(false);
        toggle.current?.focus();
      }
    }
    document.addEventListener("keydown", closeMenu);
    return () => document.removeEventListener("keydown", closeMenu);
  }, [open]);
  return (
    <header>
      <div className="wrap">
        <Link className="brand" to="/">
          <span aria-hidden="true" />
          Credit<em>Lens</em>
        </Link>
        <button
          className="mobile"
          type="button"
          onClick={() => setOpen(!open)}
          ref={toggle}
          aria-expanded={open}
          aria-controls="navigation"
        >
          {open ? <X /> : <Menu />} Menu
        </button>
        <nav id="navigation" className={open ? "open" : ""}>
          {Object.entries({
            "/simulator": "Simulator",
            "/what-if": "What-if",
            "/batch": "Batch Prediction",
          }).map(([to, t]) => (
            <NavLink key={to} to={to}>
              {t}
            </NavLink>
          ))}
          <NavLink to="/insights" className="modelLink">
            <ScanLine aria-hidden="true" /> Behind the model
          </NavLink>
          <a className="external" href={github}>
            GitHub <ArrowUpRight />
          </a>
        </nav>
      </div>
    </header>
  );
}
function Illustration({ estimate, threshold }: { estimate?: number; threshold?: number }) {
  const tick = estimate === undefined ? -1 : Math.round(70 * estimate);
  const loan = presets[0];
  return (
    <div className="art">
      <svg aria-hidden="true" viewBox="0 0 600 500" preserveAspectRatio="xMidYMid slice">
        {Array.from({ length: 53 }, (_, i) => (
          <path
            key={String(i)}
            d={`M-80 ${75 + i * 8} C180 ${-190 + i * 11} 355 ${660 - i * 7} 710 ${100 + i * 9}`}
          />
        ))}
      </svg>
      <div className="sample">
        <div className="row">
          <span>
            <ScanLine /> Loan 001
          </span>
          <small>Illustrative example</small>
        </div>
        <div className="gauge">
          <svg viewBox="0 0 260 140" aria-hidden="true">
            {Array.from({ length: 71 }, (_, i) => (
              <line
                key={String(i)}
                transform={`rotate(${(i * 180) / 70 - 90} 130 130)`}
                x1="130"
                x2="130"
                y1="5"
                y2={i === tick ? 38 : 26}
                stroke={i <= tick ? "var(--brown)" : "#e9e5e2"}
                strokeWidth={i === tick ? 5 : 3}
              />
            ))}
          </svg>
          <div>
            <span
              data-risk={
                estimate !== undefined && threshold !== undefined
                  ? riskTone(estimate, threshold)
                  : undefined
              }
            >
              {estimate === undefined ? "—" : pct(estimate).slice(0, -1)}
              <em>%</em>
            </span>
            <small>Estimated risk score</small>
          </div>
        </div>
        <div className="facts">
          {Object.entries({
            "Loan amount": number(loan.loan_amount),
            "Credit score": number(loan.credit_score),
            "Debt-to-income": `${loan.debt_to_income_pct}%`,
          }).map(([k, v]) => (
            <div key={k}>
              <small>{k}</small>
              <strong>{v}</strong>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
const illustration = [presets[0], { ...presets[0], debt_to_income_pct: 25 }];
function Home({ s }: { s: Session }) {
  const preview = useTask<Result>();
  const load = useEffectEvent(() => {
    preview.run((signal) => score(illustration, signal, false));
  });
  useEffect(() => {
    load();
  }, []);
  const scores = preview.data?.results.map((p) => p.score);
  const diff = scores ? delta(scores[0], scores[1]) : 0;
  return (
    <>
      <section className="grid hero">
        <div>
          <span className="tag">
            <span /> Synthetic inputs
          </span>
          <h1>
            A clearer view of <br />
            <em>credit risk.</em>
          </h1>
          <p>Score a fictional loan, compare two applicants or explore a portfolio of 250 loans.</p>
          <div className="actions">
            <Link className="btn primary" to="/insights">
              Behind the model <ArrowUpRight />
            </Link>
            <Link
              className="btn simulatorLink"
              to="/simulator"
              onClick={() => s.inspect(preset(0))}
            >
              Try Simulator <ArrowRight />
            </Link>
          </div>
          <Link className="portfolioLink" to="/batch" onClick={() => s.load(null)}>
            <Layers /> Explore sample portfolio
          </Link>
          <small>Fictional data only. This demo cannot approve or reject loans.</small>
        </div>
        <Illustration estimate={scores?.[0]} threshold={preview.data?.threshold} />
      </section>
      <section className="worked grid">
        <div>
          <small>What-if example</small>
          <h2>What changes with less debt?</h2>
          <p>
            Lower the debt-to-income ratio from {presets[0].debt_to_income_pct}% to 25% while
            keeping the other seven inputs fixed.
          </p>
          <Link to="/what-if" onClick={() => s.explore(preset(0))}>
            Try What-if <ArrowRight />
          </Link>
        </div>
        <div className="card illustration">
          <div className="row">
            <strong>Estimated risk score</strong>
            <span className="tag">
              <ArrowDownRight /> {scores ? `${diff.toFixed(2)} pp` : "…"}
            </span>
          </div>
          {scores?.map((n, i) => (
            <div className="barrow" key={illustration[i].debt_to_income_pct}>
              <small>{illustration[i].debt_to_income_pct}% DTI</small>
              <div className="scale">
                <div style={{ width: pct(n) }} />
              </div>
              <strong data-risk={preview.data && riskTone(n, preview.data.threshold)}>
                {pct(n)}
              </strong>
            </div>
          ))}
          {preview.failure && (
            <button
              type="button"
              onClick={() => preview.run((signal) => score(illustration, signal, false))}
            >
              Retry example
            </button>
          )}
          <small>Illustrative example · Difference in percentage points</small>
        </div>
      </section>
      <section className="row closing">
        <div>
          <small>Research · 20,000 loans · 10 classifiers</small>
          <h2>
            Behind the <em>model</em>
          </h2>
          <p>
            Explore the training data, compare classifiers and see where the model made mistakes.
          </p>
        </div>
        <div className="actions">
          <Link className="btn primary" to="/insights">
            Explore Model Insights <ArrowRight />
          </Link>
          <a href={github}>
            GitHub <ArrowUpRight />
          </a>
        </div>
      </section>
    </>
  );
}

function App() {
  const [accepted, setAccepted] = useState(() => {
    try {
      return sessionStorage.getItem("creditlens-demo-consent-v1") === "yes";
    } catch {
      return false;
    }
  });
  const s = useSession();
  if (!accepted)
    return (
      <Welcome
        accept={() => {
          try {
            sessionStorage.setItem("creditlens-demo-consent-v1", "yes");
          } catch {
            /* Keep consent in memory if storage is unavailable. */
          }
          setAccepted(true);
        }}
      />
    );
  return (
    <BrowserRouter>
      <Navigation />
      <main className="wrap">
        <Routes>
          <Route path="/" element={<Home s={s} />} />
          <Route path="/simulator" element={<Simulator s={s} />} />
          <Route path="/what-if" element={<Simulator s={s} what />} />
          <Route path="/batch" element={<Batch s={s} />} />
          <Route path="/insights" element={<Insights />} />
        </Routes>
      </main>
      <footer className="wrap">
        CreditLens · Fictional data only. This demo cannot approve or reject loans.
      </footer>
    </BrowserRouter>
  );
}
const root = document.getElementById("root");
if (root) createRoot(root).render(<App />);
