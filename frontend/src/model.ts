import demo from "./generated/demo.json";
import { useRef, useState } from "react";

export const fields = {
  loan_amount: ["Loan amount", "amount"],
  loan_duration_months: ["Loan term", "months"],
  credit_score: ["Credit score", "points"],
  num_prev_loans: ["Previous loans", "loans"],
  years_employed: ["Employment duration", "years"],
  debt_to_income_pct: ["Debt-to-income", "%"],
  income: ["Annual income", "amount"],
  account_balance: ["Account balance", "amount"],
} as const;
export type Key = keyof typeof fields;
export const keys = Object.keys(fields) as Key[];
export const optional = new Set<Key>(["income", "years_employed", "account_balance"]);
export type Draft = Record<Key, string>;
export type Loan = Record<Key, number | null>;
export const presets: Loan[] = demo.presets;
export const exampleResults = demo.results as Prediction[];
export const modelInfo: Info = demo.info;
export const scenarioExample = demo.scenario;
export const record = <T>(get: (key: Key) => T) =>
  Object.fromEntries(keys.map((k) => [k, get(k)])) as Record<Key, T>;
export const draft = (loan: Loan) => record((k) => String(loan[k] ?? ""));
export const parse = (value: string) => (value.trim() === "" ? null : Number(value));
export const values = (d: Draft) => record((k) => parse(d[k]));
export function error(k: Key, input: string) {
  const v = input.trim();
  if (!v) return optional.has(k) ? "" : "Enter a value.";
  return /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(v) && Number.isFinite(Number(v))
    ? ""
    : "Enter a finite number using a decimal point.";
}
export const number = (n: number | null) =>
  n === null ? "Unknown" : n.toLocaleString("en-US", { maximumSignificantDigits: 17 });
export const pct = (n: number, digits = 2) => `${(100 * n).toFixed(digits)}%`;
export const label = (n: number) => (n ? "Predicted default" : "Predicted non-default");
export const delta = (a: number, b: number) => 100 * (b - a);
export function precise(n: number, other: number, threshold = other) {
  for (let digits = 2; digits <= 8; digits++) {
    const rounded = n.toFixed(digits);
    if ([other, threshold].every((v) => v === n || Number(rounded) !== Number(v.toFixed(digits))))
      return rounded;
  }
  return String(n);
}
export interface Prediction {
  score: number;
  label: 0 | 1;
  indicators: string[] | null;
  missing: Key[];
}
export interface Version {
  threshold: number;
  version: string;
}
export interface Result extends Version {
  precomputed?: boolean;
  results: Prediction[];
}
export interface Info extends Version {
  name: string;
  source: string;
  rows: number;
}
export type Metric = "accuracy" | "roc_auc" | "pr_auc" | "f1";
export interface Group {
  count: number;
  defaults: number;
  wilson95: [number, number];
}
export interface NumericSeries {
  grouping?: "values" | "deciles";
  missing: number;
  bins: (Group & { low: number; high: number })[];
}
type Availability = Record<"missing" | "observed", Group>;
export interface Exploration extends Group {
  additional?: Record<string, NumericSeries>;
  credit_score: NumericSeries;
  debt_to_income_pct: NumericSeries;
  account_balance: Availability;
  years_employed: Availability;
  education_level: Availability;
  marital_status: Availability;
  income: Availability;
  num_dependents: Availability;
  monthly_expenses: Availability;
}
export interface Series {
  roc: [number, number][];
  pr: [number, number][];
  roc_auc: number;
  pr_auc: number;
  threshold: number;
}
export interface Evaluation {
  count: number;
  threshold: number;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
  precision: number;
  recall: number;
  forest_trees: number;
  bands: { band: string; count: number; fp: number; fn: number }[];
  curves: { neural_network: Series; random_forest: Series };
}
export interface Research {
  exploration?: Exploration;
  evaluation?: Evaluation;
  source: string;
  models: ({ name: string } & Record<Metric, number>)[];
  comparison: Record<string, string | number>[];
}
async function api<T>(path: string, signal: AbortSignal, body: unknown): Promise<T> {
  const r = await fetch(`/api/${path}`, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(45000)]),
    cache: "no-store",
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (r.status === 429)
    throw new Error(
      `Prediction service is busy. Retry in ${r.headers.get("Retry-After") ?? 60} seconds.`,
    );
  if (!r.ok) {
    if (r.status === 422) {
      const first = (await r.json()).detail[0];
      const [, group, index, key] = first.loc;
      throw new Error(
        `${group === "loans" && key ? `Row ${index + 1}, ${key}` : group} · ${first.msg}`,
      );
    }
    throw new Error("Service unavailable. Check the API and try again.");
  }
  if (!r.headers.get("content-type")?.includes("application/json"))
    throw new Error("Prediction service is starting. Please retry shortly.");
  return r.json();
}
export async function score(
  loans: Loan[],
  signal: AbortSignal,
  warm: () => Promise<boolean>,
  details = true,
): Promise<Result> {
  const ready = await warm();
  signal.throwIfAborted();
  if (!ready)
    throw new Error("Prediction service is unavailable. Retry or try a built-in example.");
  if (loans.length === 1 && details) {
    const { threshold, version, ...prediction } = await api<Prediction & Version>(
      "predict",
      signal,
      loans[0],
    );
    return { threshold, version, results: [prediction] };
  }
  return api<Result>("predict/batch", signal, { loans, indicators: details });
}
type Status<T> = { data?: T; busy?: boolean; failure?: string; edited?: boolean };
export function useTask<T>() {
  const [status, set] = useState<Status<T>>({});
  const current = useRef<AbortController | null>(null);
  function clear(edited = false) {
    current.current?.abort();
    current.current = null;
    set({ edited });
  }
  async function run(work: (signal: AbortSignal) => Promise<T>) {
    if (current.current) return;
    const controller = new AbortController();
    current.current = controller;
    set({ busy: true });
    try {
      const data = await work(controller.signal);
      if (!controller.signal.aborted) set({ data });
    } catch (e) {
      if (!controller.signal.aborted)
        set({
          failure:
            e instanceof DOMException && e.name === "TimeoutError"
              ? "The request timed out. Please retry."
              : e instanceof TypeError
                ? "Connection failed. Check the service and retry."
                : String((e as Error).message),
        });
    } finally {
      if (current.current === controller) current.current = null;
    }
  }
  return { ...status, clear, run };
}
export const github = "https://github.com/LouisTran1701/CreditLens";

// This display band never changes the prediction label or the saved threshold.
export function riskTone(score: number, threshold: number) {
  if (Math.abs(score - threshold) <= 0.05 + Number.EPSILON) return "near";
  return score > threshold ? "high" : "low";
}
export function changeText(pp: number) {
  if (pp === 0) return "No change";
  if (Math.abs(pp) < 0.005) return "Almost no change";
  return `${pp > 0 ? "+" : ""}${pp.toFixed(2)} pp`;
}
