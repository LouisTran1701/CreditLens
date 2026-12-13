import { useState } from "react";
import sample from "../../examples/synthetic/predict.csv?raw";
import { draft, presets, useTask, type Draft, type Result } from "./model";
import { readCSV } from "./csv";

export function applicant(input: Draft, index = -1) {
  return { input, original: input, index };
}
export const preset = (i: number) => applicant(draft(presets[i]), i);
export const initialFilters = { query: "", label: "", order: 0, page: 0 };
export function useSession() {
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
    upload.run(async () => readCSV(source ? await source.text() : sample));
  }
  return {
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
