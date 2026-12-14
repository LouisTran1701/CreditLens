import { useState } from "react";
import { useService } from "./service";
import {
  draft,
  presets,
  useTask,
  keys,
  exampleResults,
  modelInfo,
  scenarioExample,
  values,
  score,
  type Draft,
  type Loan,
  type Prediction,
  type Result,
} from "./model";
import { readCSV } from "./csv";

export function applicant(input: Draft, index = -1, saved?: Prediction) {
  return { input, original: input, index, saved };
}
export const preset = (i: number) => applicant(draft(presets[i]), i, exampleResults[i]);

type Person = ReturnType<typeof applicant>;
function cached(person: Person, loan: Loan) {
  if (!person.saved) return;
  const original = values(person.original);
  if (keys.every((k) => loan[k] === original[k])) return person.saved;
  if (keys.every((k) => original[k] === presets[0][k] && loan[k] === scenarioExample[k]))
    return exampleResults[presets.length];
}

export async function runExamples(
  people: Person[],
  loans: Loan[],
  signal: AbortSignal,
  warm: () => Promise<boolean>,
): Promise<Result> {
  const results = people.map((p, i) => cached(p, loans[i]));
  if (results.every((r): r is Prediction => !!r)) {
    return { ...modelInfo, results, precomputed: true };
  }
  return score(loans, signal, warm);
}

export async function sampleResults(): Promise<Result> {
  const { default: sample } = await import("./generated/portfolio.json");
  if (sample.version !== modelInfo.version || sample.threshold !== modelInfo.threshold)
    throw new Error("Sample version mismatch. Refresh to load the current demo.");
  return { ...sample, results: sample.results as Prediction[], precomputed: true };
}

export const initialFilters = { query: "", label: "", order: 0, page: 0 };
export function useSession() {
  const service = useService();
  const [a, setA] = useState(() => preset(0));
  const [b, setB] = useState(() => preset(1));
  const [pair, setPair] = useState(false);
  const [scenario, setScenario] = useState(() => preset(0));
  const [filters, setFilters] = useState(initialFilters);
  const simulation = useTask<Result>();
  const change = useTask<Result>();
  const batch = useTask<Result>();
  const upload = useTask<ReturnType<typeof readCSV>>();
  const [file, setFile] = useState<File | null>(null);
  function inspect(loan: ReturnType<typeof applicant>) {
    simulation.clear();
    setPair(false);
    setA(loan);
  }
  function explore(loan: ReturnType<typeof applicant>) {
    change.clear();
    setScenario(loan);
  }
  function load(source: File | null) {
    upload.clear();
    batch.clear();
    setFile(source);
    setFilters(initialFilters);
    upload.run(async () =>
      readCSV(
        source
          ? await source.text()
          : (await import("../../examples/synthetic/predict.csv?raw")).default,
      ),
    );
  }
  return {
    service,
    a,
    setA,
    b,
    setB,
    pair,
    setPair,
    scenario,
    setScenario,
    filters,
    setFilters,
    simulation,
    change,
    batch,
    upload,
    load,
    file,
    inspect,
    explore,
  };
}
export type Session = ReturnType<typeof useSession>;
