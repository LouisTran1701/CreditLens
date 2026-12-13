import { expect, it } from "vitest";
import Papa from "papaparse";
import sample from "../../examples/synthetic/predict.csv?raw";
import { riskTone, changeText, delta, draft, keys, precise, presets, values } from "./model";
import { readCSV, exportCSV, headers } from "./csv";
const row = "0007,15000,36,650,0,,35,0,";
const header = headers.join(",");
it("keeps IDs, missing fields, zeroes and score precision through export", () => {
  const batch = readCSV([header, row, row, row.replace("0007", "")].join("\n"));
  expect(batch.invalid).toBe(0);
  expect(batch.missing.income).toBe(0);
  expect(batch.missing.account_balance).toBe(3);
  const scores = [0.5000000000000001, 0.3, 0.1];
  const csv = exportCSV(batch.rows, {
    version: "v",
    threshold: 0.5,
    results: scores.map((score) => ({
      score,
      label: score >= 0.5 ? 1 : 0,
      indicators: null,
      missing: [],
    })),
  });
  const data = Papa.parse<string[]>(csv).data.slice(1);
  expect(data.map((r) => r[0])).toEqual(["0007", "0007", "3"]);
  expect(data.map((r) => Number(r[9]))).toEqual(scores);
  expect(data[0].slice(1, 9)).toEqual(row.split(",").slice(1));
});
it("validates cells, headers and size limits", () => {
  expect(() => readCSV("")).toThrow();
  expect(() => readCSV(header)).toThrow();
  expect(() => readCSV("income\n1")).toThrow(/missing columns/);
  expect(() => readCSV(`${header},income\n${row}`)).toThrow(/duplicate/);
  const bad = readCSV(`${header},extra\n${row.replace("650", "bad")},ignored`);
  expect(bad.extra).toEqual(["extra"]);
  expect(bad.issues[0]).toMatch(/Row 2 · credit_score/);
  expect(bad.invalid).toBe(1);
  expect(readCSV(header + `\n${row}`.repeat(5000)).rows).toHaveLength(5000);
  expect(() => readCSV(header + `\n${row}`.repeat(5001))).toThrow(/5,000/);
});
it("loads all samples and projects only model inputs", () => {
  const data = readCSV(sample);
  expect(data.rows).toHaveLength(250);
  expect(data.invalid).toBe(0);
  expect(Object.keys(values(data.rows[0].input))).toEqual(keys);
  for (const p of presets) expect(values(draft(p))).toEqual(p);
});
it("computes differences before rounding", () => {
  expect(delta(0.30003, 0.30006)).toBeCloseTo(0.003);
  expect(precise(delta(0.30003, 0.30006), 0)).toBe("0.003");
  expect(precise(-0.003, 0)).toBe("-0.003");
  expect(precise(53.999, 80, 54)).toBe("53.999");
});

it("uses a visual 5 pp band and formats only the difference", () => {
  expect([0.48, 0.49, 0.54, 0.59, 0.6].map((s) => riskTone(s, 0.54))).toEqual([
    "low",
    "near",
    "near",
    "near",
    "high",
  ]);
  expect(changeText(0)).toBe("No change");
  expect(changeText(0.003)).toBe("Almost no change");
  expect(changeText(-0.00005)).toBe("Almost no change");
  expect(changeText(-78.55555)).toBe("-78.56 pp");
  expect(changeText(0.125)).toBe("+0.13 pp");
});
