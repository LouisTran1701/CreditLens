import { expect, test, type Page } from "@playwright/test";

async function accept(page: Page) {
  await page.getByRole("checkbox").check();
  await page.getByRole("button", { name: "Enter CreditLens" }).click();
}

test("all sample journeys work without an API", async ({ page }) => {
  const calls: string[] = [];
  await page.route("**/api/**", (route) => {
    calls.push(new URL(route.request().url()).pathname);
    return route.abort();
  });
  await page.goto("/insights");
  for (const tab of ["Benchmark", "Evaluation", "Feature Engineering", "Data Exploration"]) {
    await page.getByRole("tab", { name: tab }).click();
    await expect(page.getByRole("tabpanel")).toBeVisible();
  }
  expect(calls).toEqual([]);
  await page.goto("/");
  await expect(page.locator(".gauge")).toContainText("87.70%");
  await expect(page.locator(".worked")).toContainText("-75.56 pp");
  await page.getByText("Try What-if").click();
  await accept(page);
  await page.getByText("Run comparison").click();
  await expect(page.locator(".big")).toHaveText("-75.56 pp");
  await page.goto("/simulator");
  for (const name of ["Example 02", "Example 03", "Example 01"]) {
    await page.getByRole("combobox").click();
    await page.getByRole("option", { name }).click();
    await page.getByText("Run prediction").click();
    await expect(page.getByText("Precomputed example")).toBeVisible();
  }
  await page.getByText("Add other applicant to compare").click();
  await page.getByText("Run comparison").click();
  await expect(page.locator(".riskCard")).toHaveCount(2);
  await page.goto("/batch");
  await page.getByText("Try sample dataset").click();
  await page.getByText("Run batch prediction").click();
  await expect(page.getByRole("status")).toContainText("250 loans scored");
  expect(new Set(calls)).toEqual(new Set(["/api/health"]));
});

test("one health check serves a pending edit and skips the superseded request", async ({
  page,
}) => {
  const health = Promise.withResolvers<void>();
  let checks = 0;
  await page.route("**/api/health", async (route) => {
    checks++;
    await health.promise;
    await route.fulfill({ json: { ready: true } });
  });
  const posted: number[] = [];
  await page.route("**/api/predict", async (route) => {
    posted.push(route.request().postDataJSON().credit_score);
    await route.fulfill({
      json: { score: 0.4, label: 0, missing: [], indicators: [], threshold: 0.54, version: "test" },
    });
  });
  await page.goto("/");
  await page.getByText("Try Simulator").click();
  await accept(page);
  await page.getByLabel("Credit score").fill("700");
  await page.getByText("Run prediction").click();
  await expect(page.getByText("Starting prediction service…")).toBeVisible();
  await page.getByLabel("Credit score").fill("720");
  await expect(page.getByText(/Inputs changed/)).toBeVisible();
  await page.getByText("Run prediction").click();
  expect(posted).toEqual([]);
  health.resolve();
  await expect(page.getByText("Live prediction", { exact: true })).toBeVisible();
  expect(posted).toEqual([720]);
  expect(checks).toBe(1);
});
