import { test, expect } from "@playwright/test";
test("feature cutoffs, importance and synchronized ranking", async ({ page }) => {
  await page.goto("/insights");
  await page.getByRole("checkbox").check();
  await page.getByRole("button", { name: "Enter CreditLens" }).click();
  const tab = async (name: string) => {
    await page.getByRole("tab", { name }).click();
    await expect(page.locator("body")).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      page.viewportSize()?.width ?? 0,
    );
  };
  await tab("Feature Engineering");
  const score = page.getByRole("spinbutton", { name: "Credit score" });
  await expect(score).toHaveValue("620");
  for (const [value, flags] of [
    ["579", "00"],
    ["580", "10"],
    ["649", "10"],
    ["650", "11"],
  ]) {
    await score.fill(value);
    await expect(page.locator(".flagRow strong")).toHaveText(flags.split(""));
  }
  await score.fill("851");
  await expect(page.locator(".flagRow")).toHaveCount(0);
  await page.getByText("Reset score").click();
  await expect(score).toHaveValue("620");
  await tab("Evaluation");
  await expect(page.locator(".evidenceBars li")).toHaveCount(10);
  await expect(page.locator(".evidenceBars li").first()).toContainText("9.21 pp");
  await tab("Benchmark");
  const picker = page.getByRole("combobox", { name: "Benchmark metric" });
  for (const metric of ["PR-AUC", "ROC-AUC", "F1", "Accuracy"]) {
    await picker.click();
    await page.getByRole("option", { name: metric, exact: true }).click();
    const rows = await page.locator(".ranking li span").allTextContents();
    expect(rows).toHaveLength(10);
    expect(rows[0]).toBe(metric === "PR-AUC" ? "LightGBM" : "Neural Network (MLP)");
    await expect(page.locator(".leaderboard tbody th")).toContainText(rows);
  }
  await page.getByRole("button", { name: /PR-AUC/ }).click();
  await expect(picker).toContainText("PR-AUC");
});
