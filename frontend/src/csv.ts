import Papa from "papaparse";
import { error, keys, record, values, type Draft, type Result } from "./model";
export const headers = ["row ID", ...keys];
export const template = `data:text/csv;charset=utf-8,${encodeURIComponent(`${headers.join(",")}\r\n`)}`;
export type Row = { id: string; input: Draft };
export function readCSV(text: string) {
  const { data, errors } = Papa.parse<string[]>(text, {
    delimiter: ",",
    skipEmptyLines: true,
    preview: 5002,
  });
  if (data.length > 5001)
    throw new Error("Too many rows. Split the file into batches of up to 5,000 loans.");
  if (data.length < 2) throw new Error("Include headers and at least one loan.");
  const header = data[0].map((x) => x.trim());
  if (new Set(header).size !== header.length) throw new Error("Rename duplicate column headers.");
  const absent = keys.filter((k) => !header.includes(k));
  if (absent.length) throw new Error(`Add missing columns: ${absent.join(", ")}`);
  const extra = header.filter((k) => !headers.includes(k));
  const missing = record(() => 0);
  const invalid = new Set<number>();
  const issues: string[] = [];
  function issue(i: number, msg: string) {
    invalid.add(i);
    issues.push(`Row ${i + 1} · ${msg}`);
  }
  for (const e of errors) issue(e.row ?? 0, `Check quotes. ${e.message}`);
  const rows = data.slice(1).map((cells, index) => {
    const i = index + 1;
    if (cells.length !== header.length)
      issue(i, `Expected ${header.length} columns. Check delimiters.`);
    const input = record((k) => {
      const value = cells[header.indexOf(k)]?.trim() ?? "";
      if (!value) missing[k]++;
      const msg = error(k, value);
      if (msg) issue(i, `${k} · ${msg}`);
      return value;
    });
    const raw = cells[header.indexOf("row ID")];
    return { input, line: i + 1, id: raw?.trim() ? raw : String(i) };
  });
  return { rows, extra, missing, issues, invalid: invalid.size };
}
export function exportCSV(rows: Row[], result: Result) {
  return Papa.unparse({
    fields: [...headers, "default_probability", "Predicted-Loan-Default"],
    data: rows.map(({ id, input }, i) => {
      const row = values(input);
      const { score, label } = result.results[i];
      return [id, ...keys.map((k) => row[k]), score, label];
    }),
  });
}
