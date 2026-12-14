import { expect, test, type Page } from "@playwright/test";
import { existsSync, readFileSync } from "node:fs";
import Papa from "papaparse";

async function enter(page: Page, path: string) {
  await page.goto(path);
  await page.getByRole("checkbox").check();
  await page.getByRole("button", { name: "Enter CreditLens" }).click();
}
async function fits(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
    page.viewportSize()?.width ?? 0,
  );
}
test("simulator, equality, changes, reset and paired comparison", async ({ page }) => {
  await enter(page, "/");
  await expect(page.locator(".hero h1")).toHaveText("A clearer view of credit risk.");
  await expect(page.locator(".hero a").first()).toHaveAttribute("href", "/insights");
  await expect(page.locator(".gauge")).toContainText("87.70%");
  await fits(page);
  await page.getByText("Try Simulator").click();
  const amount = page.getByLabel("Loan amount");
  await expect(page.locator(".requiredMark")).toHaveCount(5);
  await expect(amount).toHaveValue("41332.67");
  await amount.fill("");
  await page.getByText("Run prediction").click();
  await expect(amount).toBeFocused();
  await amount.fill("41332.67");
  await page.getByText("Run prediction").press("Enter");
  await expect(page.locator(".big")).toContainText("87.70%");
  await expect(page.locator(".riskCard .big")).toHaveAttribute("data-risk", "high");
  await expect(page.locator(".riskCard [data-risk]")).toHaveCount(1);
  await expect(page.locator(".riskCard .scale i")).toHaveCSS("width", "2px");
  await expect(page.locator(".riskCard .scale i strong")).toContainText("Threshold 54.00%");
  await fits(page);
  await page.getByText("What-if scenario").click();
  await page.getByText("Run comparison").click();
  await expect(page.locator(".big")).toContainText("No change");
  await page.getByLabel("Debt-to-income").fill("25.12345");
  await expect(page.locator(".inputChanges strong").last()).toHaveText("25.12345");
  await expect(page.locator(".inputChanges svg")).toBeVisible();
  await page.getByLabel("Debt-to-income").fill("25");
  await expect(page.locator(".modified")).toHaveCount(1);
  await expect(page.locator(".inputChanges")).toContainText("39.3");
  await expect(page.locator(".inputChanges")).toContainText("25");
  await page.getByText("Run comparison").click();
  await expect(page.locator(".big")).toContainText("-75.56 pp");
  await expect(page.locator(".pair h2").first()).toHaveAttribute("data-risk", "high");
  await expect(page.locator(".pair h2").last()).toHaveAttribute("data-risk", "low");
  const colors = await page
    .locator(".pair > div")
    .evaluateAll((cards) =>
      cards.map((card) => [getComputedStyle(card).backgroundColor, getComputedStyle(card).color]),
    );
  expect(colors[0]).toEqual(colors[1]);
  await fits(page);
  await page.getByText("Reset").click();
  await expect(page.locator(".modified")).toHaveCount(0);
  await page.getByLabel("Loan amount").fill("6000000");
  await page.getByLabel("Loan term").fill("2");
  await page.locator(".modified").first().hover();
  const boxes = await page
    .locator(".modified")
    .evaluateAll((rows) => rows.map((row) => row.getBoundingClientRect()));
  expect(boxes[1].top - boxes[0].bottom).toBeGreaterThanOrEqual(8);
  await fits(page);
  await page.goBack();
  await expect(page.getByLabel("Debt-to-income")).toHaveValue("39.3");
  await expect(page.locator(".editor .addApplicant")).toHaveCount(0);
  await page.getByText("Add other applicant to compare").click();
  await page.getByLabel("Account balance").last().fill("-42");
  await page.getByLabel("Annual income").last().fill("");
  await page.getByLabel("Previous loans").last().fill("7");
  await page.getByText("Run comparison").click();
  await expect(page.locator(".duel .lead")).toHaveCount(7);
  const mark = (metric: string) =>
    page.locator(".duel tr").filter({ hasText: metric }).locator(".lead");
  await expect(mark("Credit score")).toHaveText("683");
  await expect(mark("Debt-to-income")).toHaveText("10.8%");
  await expect(mark("Account balance")).toHaveText("3,798.27");
  await expect(mark("Annual income")).toHaveCount(0);
  await expect(mark("Previous loans")).toHaveCount(0);
  await expect(page.locator(".duel i")).toHaveCount(0);
  await page.locator(".duel").getByText("Credit score").click();
  await expect(page.locator("#metricExplanation")).toContainText(
    "Applicant B has the higher credit score",
  );
  await expect(page.locator(".duel")).toContainText("Equal");
  for (const key of ["Annual income", "Account balance"])
    await expect(page.locator(".duel tr").filter({ hasText: key }).locator("i")).toHaveCount(0);
  await fits(page);
  await page.getByLabel("Credit score").first().fill("555");
  await expect(page.locator(".duel")).toHaveCount(0);
  await page.getByRole("button", { name: "Remove applicant B" }).click();
  await expect(page.getByLabel("Credit score")).toHaveValue("555");
});
test("portfolio stays ordered on export and preserves filtered state", async ({ page }) => {
  await enter(page, "/");
  await page.getByText("Explore sample portfolio").click();
  await expect(page.getByRole("status")).toContainText("250 valid");
  await fits(page);
  const request = page.waitForRequest("**/api/predict/batch");
  await page.getByText("Run batch prediction").click();
  expect(Object.keys((await request).postDataJSON().loans[0])).toHaveLength(8);
  await expect(page.getByRole("status")).toContainText("250 loans scored");
  const totals = await page.locator(".stats").innerText();
  await page.getByRole("combobox", { name: "Class" }).click();
  await page.getByRole("option", { name: "Predicted default", exact: true }).click();
  await page.getByRole("button", { name: /Score/ }).click();
  await page.getByText("Next", { exact: true }).click();
  const id = await page.locator(".loans summary").first().innerText();
  const score = await page.locator(".loans tbody tr").first().locator("td").nth(1).innerText();
  await fits(page);
  const download = page.waitForEvent("download");
  await page.getByText("Export all rows").click();
  const file = await (await download).path();
  const exported = Papa.parse<string[]>(readFileSync(file, "utf8")).data.slice(1);
  expect(exported).toHaveLength(250);
  expect(exported.map((row) => row[0])).toEqual(
    Array.from({ length: 250 }, (_, i) => `SYN-${String(i + 1).padStart(5, "0")}`),
  );
  expect(await page.locator(".stats").innerText()).toBe(totals);
  await page.getByText("Inspect", { exact: true }).first().click();
  await page.getByText("Run prediction").click();
  await expect(page.locator(".big")).toContainText(score);
  await page.goBack();
  await expect(page.locator(".loans summary").first()).toHaveText(id);
  await page.locator(".loans a").nth(1).click();
  await page.getByText("Run comparison").click();
  await expect(page.locator(".pair")).toContainText(score);
  await page.goBack();
  await page.reload();
  await expect(page.locator(".loans")).toHaveCount(0);
});
test("insights, sorting and navigation", async ({ page }) => {
  let requests = 0;
  page.on("request", (r) => {
    if (r.url().endsWith("/api/benchmark")) requests++;
  });
  await enter(page, "/insights");
  const tabs = page.getByRole("tab");
  const panel = page.getByRole("tabpanel");
  await expect(tabs).toHaveCount(4);
  await expect(tabs.first()).toHaveAttribute("aria-selected", "true");
  await expect(panel).toContainText("38.66%");
  await expect(page.locator(".plot button")).toHaveCount(20);
  await expect(page.locator(".plot polygon")).toHaveCount(2);
  await expect(page.locator(".plot rect")).toHaveCount(20);
  await expect(page.locator(".plot strong")).toHaveText(["574", "650", "36.2%"]);
  await expect(page.locator(".inspectRate").last()).toContainText("+15.65 percentage points vs D7");
  await page.locator(".plot button").last().click();
  await expect(page.locator(".inspectRate").last()).toContainText("1,079 defaults");
  await fits(page);
  await tabs.first().press("ArrowRight");
  await expect(tabs.nth(1)).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(panel).toContainText("+5.40");
  await expect(panel).toContainText("216");
  await fits(page);
  await tabs.nth(1).press("End");
  await page.keyboard.press("Space");
  await expect(panel).toContainText("222 loans");
  await expect(panel).toContainText("79 loans");
  await expect(panel.locator("polyline")).toHaveCount(4);
  const sources = panel.locator(".sources a");
  await expect(sources).toHaveCount(2);
  for (const link of await sources.all()) {
    const href = await link.getAttribute("href");
    expect(href).toContain("/blob/main/notebook/");
    const filename = href?.split("/").pop();
    expect(existsSync(`../notebook/${filename}`), `Missing notebook: ${filename}`).toBe(true);
  }
  await fits(page);
  await tabs.last().press("ArrowLeft");
  await page.keyboard.press("Enter");
  await expect(page.locator("tbody tr")).toHaveCount(10);
  for (const name of ["Accuracy", "F1", "ROC-AUC", "PR-AUC"]) {
    const button = page.getByRole("button", { name: new RegExp(name) });
    await button.click();
    if (name === "Accuracy") await button.click();
    await expect(page.locator("tbody tr").first()).toContainText(
      name === "PR-AUC" ? "LightGBM" : "Neural Network",
    );
    await expect(page.locator("tbody tr.peach")).toContainText("Selected");
  }
  await tabs.nth(2).press("Home");
  await page.keyboard.press("Space");
  await tabs.nth(2).click();
  await expect(page.locator("tbody tr").first()).toContainText("LightGBM");
  expect(requests).toBe(1);
  await expect(page.getByText("20,000 training rows", { exact: false })).toBeVisible();
  await fits(page);
  const menu = page.getByRole("button", { name: "Menu" });
  if (await menu.isVisible()) {
    await menu.click();
    await page.keyboard.press("Escape");
    await expect(menu).toBeFocused();
  }
});
test("retry and discard an outdated response", async ({ page }) => {
  await enter(page, "/simulator");
  await page.route("**/api/predict", (route) => route.abort(), { times: 1 });
  await page.getByText("Run prediction").click();
  await page.getByText("Retry", { exact: true }).click();
  await expect(page.locator(".big")).toBeVisible();
  const stalled = Promise.withResolvers<void>();
  await page.route("**/api/predict", async (route) => {
    await stalled.promise;
    await route.continue();
  });
  const request = page.waitForRequest("**/api/predict");
  await page.getByText("Run prediction").click();
  await request;
  await page.getByLabel("Loan amount").fill("10000");
  stalled.resolve();
  await expect(page.getByText(/Inputs changed/)).toBeVisible();
  await expect(page.locator(".big")).toHaveCount(0);
});
test("file import, validation, row IDs and live source", async ({ page }) => {
  await enter(page, "/batch");
  const info = await (await page.request.get("/api/model/info")).json();
  expect(info.source).toBe("Original labeled dataset");
  expect(info.rows).toBe(20000);
  const file = page.locator("input[type=file]");
  const header =
    "row ID,loan_amount,credit_score,debt_to_income_pct,years_employed,num_prev_loans,loan_duration_months,income,account_balance,extra";
  const row = "001,41332.67,635,39.3,,7,6,0,,test";
  const upload = (csv: string) =>
    file.setInputFiles({ name: "loans.csv", mimeType: "text/csv", buffer: Buffer.from(csv) });
  await upload("");
  await expect(page.getByRole("alert")).toContainText("at least one loan");
  await upload([header, row.replace("635", "bad")].join("\n"));
  await expect(page.getByRole("alert")).toContainText("Row 2 · credit_score");
  await expect(page.getByText("Run batch prediction")).toBeDisabled();
  await upload([header, ...Array(5001).fill(row)].join("\n"));
  await expect(page.getByRole("alert")).toContainText("Too many rows");
  await upload([header, ...Array(5000).fill(row)].join("\n"));
  await expect(page.getByText(/Ignored columns/)).toContainText("extra");
  await page.getByText("Run batch prediction").click();
  await expect(page.getByRole("status")).toContainText("5000 loans scored");
  await expect(page.locator(".loans summary").first()).toHaveText("001");
});

test("diagnostics are optional and retries are independent", async ({ page }) => {
  const response = await page.request.get("/api/benchmark");
  const { models, comparison, source } = await response.json();
  await page.route("**/api/benchmark", (route) =>
    route.fulfill({ json: { models, comparison, source } }),
  );
  await page.route("**/api/benchmark", (route) => route.abort(), { times: 1 });
  await page.route("**/api/model/info", (route) => route.abort(), { times: 1 });
  await enter(page, "/insights");
  await page.getByText("Retry benchmark").click();
  await expect(page.getByText(/Data unavailable/)).toBeVisible();
  await page.getByRole("button", { name: /Retry metadata/ }).click();
  await expect(page.getByText(/20,000 training rows/)).toBeVisible();
  await page.getByRole("tab", { name: "Evaluation" }).click();
  await expect(page.getByText(/Data unavailable/)).toBeVisible();
  await page.getByRole("tab", { name: "Benchmark" }).click();
  await expect(page.locator("tbody tr")).toHaveCount(10);
});

test("EDA selectors, pointer guide and optional missing-field table", async ({ page }) => {
  await enter(page, "/insights");
  const a = page.getByLabel("First numerical feature");
  const b = page.getByLabel("Second numerical feature");
  await expect(a).toHaveText("Credit Score");
  await expect(b).toHaveText("Debt-to-Income (DTI)");
  await a.click();
  const choices = page.getByRole("option");
  await expect(choices).toHaveCount(12);
  const keys = await choices.evaluateAll((options) =>
    options.map((o) => o.getAttribute("data-key")),
  );
  await page.keyboard.press("Escape");
  const sizes: Record<string, number> = {
    application_year: 15,
    loan_duration_months: 6,
    num_dependents: 7,
  };
  for (const key of keys) {
    if (!key) throw new Error("Missing feature");
    await a.click();
    await page.locator(`[data-key="${key}"]`).click();
    await expect(page.locator(".plot").first().locator("button")).toHaveCount(sizes[key] ?? 10);
    await expect(page.locator(".inspectRate").first()).not.toContainText("NaN");
    await fits(page);
  }
  await expect(b).toHaveText("Debt-to-Income (DTI)");
  const year = page.getByRole("option", { name: "Application Year" });
  if (page.viewportSize()?.width === 320) {
    await b.tap();
    await year.tap();
  } else {
    await b.click();
    await year.click();
  }
  const point = page.locator(".plot").last().locator("button").nth(3);
  await point.hover();
  await expect(point).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
  await expect(page.locator(".inspectRate").last()).toContainText("2013");
  expect(await point.evaluate((el) => getComputedStyle(el, "::before").width)).toBe("1px");
  const section = page.locator("section.card").filter({ hasText: "Missing fields tell" });
  await expect(section.locator(".availabilityTrack")).toHaveCount(14);
  await expect(section.locator(".highlightField")).toHaveCount(2);
  await expect(section.locator(".highlightField").first()).toContainText("account_balance");
  await expect(section.locator(".highlightField").last()).toContainText("years_employed");
  await expect(section.locator("table")).toBeHidden();
  await section.locator("summary").click();
  await expect(section.locator("tbody tr")).toHaveCount(14);
  await expect(section.locator("table")).toContainText("47.93%");
  await fits(page);
});

test("consent is required on direct entry before scoring", async ({ page }) => {
  const calls: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/")) calls.push(r.url());
  });
  await page.goto("/what-if");
  const button = page.getByRole("button", { name: "Enter CreditLens" });
  await expect(button).toBeDisabled();
  await expect(page.locator("form")).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(button).toBeVisible();
  expect(calls).toHaveLength(0);
  await fits(page);
  await page.getByRole("checkbox").check();
  await button.click();
  await expect(page.locator(".editing")).toBeVisible();
  await page.reload();
  await expect(page.locator(".editing")).toBeVisible();
});

test("CSV card opens the picker and sample action loads the portfolio", async ({ page }) => {
  await enter(page, "/batch");
  const card = page.locator(".drop");
  await expect(card).toBeVisible();
  const picker = page.waitForEvent("filechooser");
  const position = { x: 24, y: 24 };
  if (page.viewportSize()?.width === 320) await card.tap({ position });
  else await card.click({ position });
  await (await picker).setFiles([]);
  await page.getByRole("button", { name: "Try sample dataset" }).click();
  await expect(page.getByRole("status")).toContainText("250 valid");
  await fits(page);
});

test("preset menu supports keyboard selection and cancellation", async ({ page }) => {
  await enter(page, "/simulator");
  const preset = page.getByRole("combobox", { name: "Applicant A preset" });
  await preset.press("Enter");
  await expect(page.getByRole("option")).toHaveCount(3);
  await expect(page.getByRole("option", { name: "Example 01" })).toBeFocused();
  await page.keyboard.press("ArrowDown");
  await expect(page.getByRole("option", { name: "Example 02" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(preset).toHaveText("Example 01");
  await preset.press("Enter");
  await expect(page.getByRole("option", { name: "Example 01" })).toBeFocused();
  await page.keyboard.press("ArrowDown");
  await expect(page.getByRole("option", { name: "Example 02" })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(preset).toHaveText("Example 02");
  await expect(page.getByLabel("Credit score")).toHaveValue("683");
  await fits(page);
});

test("navigation prioritizes research and dropdown motion respects reduced motion", async ({
  page,
}) => {
  await enter(page, "/simulator");
  const trigger = page.getByRole("combobox", { name: "Applicant A preset" });
  const reduced = await page.evaluate(() => matchMedia("(prefers-reduced-motion: reduce)").matches);
  await page.evaluate(() => {
    document.addEventListener(
      "animationstart",
      (event) => {
        if (event.target instanceof Element && event.target.matches(".choiceMenu"))
          document.body.dataset[event.animationName] = "started";
      },
      true,
    );
  });
  await trigger.click();
  await expect(page.locator(".choiceTrigger svg")).toHaveCSS(
    "transform",
    "matrix(-1, 0, 0, -1, 0, 0)",
  );
  await expect(page.locator(".choiceMenu")).toHaveCSS(
    "animation-name",
    reduced ? "none" : "menuEnter",
  );
  await page.keyboard.press("Escape");
  await expect(page.locator(".choiceMenu")).toHaveCount(0);
  await expect(page.locator(".choiceTrigger svg")).toHaveCSS("transform", "none");
  if (!reduced) {
    await expect(page.locator("body")).toHaveAttribute("data-menu-enter", "started");
    await expect(page.locator("body")).toHaveAttribute("data-menu-exit", "started");
  }
  const menu = page.getByRole("button", { name: "Menu" });
  if (await menu.isVisible()) await menu.click();
  await expect(page.locator("nav a")).toHaveText([
    "Simulator",
    "What-if",
    "Batch Prediction",
    "Behind the model",
    "GitHub",
  ]);
  const modelLink = page.locator("nav .modelLink");
  await fits(page);
  await modelLink.click();
  await expect(modelLink).toHaveAttribute("aria-current", "page");
  await expect(page).toHaveURL(/\/insights$/);
});
