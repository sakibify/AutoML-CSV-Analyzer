import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");
const screenshotsDir =
  "C:/Users/nazmu/.gemini/antigravity/brain/b68a32ee-1655-44a9-ae3b-52f3dc7d1539/screenshots";

const EMOJI_REGEX = /\p{Extended_Pictographic}/u;

test.describe("AutoML CSV Analyzer E2E", () => {
  test.beforeAll(() => {
    fs.mkdirSync(screenshotsDir, { recursive: true });
  });

  test("classification workflow, live prediction, URL refresh, light/dark, desktop/mobile", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.goto("/");

    // Upload iris_classification.csv
    await page
      .getByTestId("csv-file-input")
      .setInputFiles(path.join(repoRoot, "sample_data", "iris_classification.csv"));

    await expect(page.getByTestId("selected-file-name")).toHaveText("iris_classification.csv");
    await page.getByTestId("start-analysis-button").click();

    await expect(page.getByTestId("result-dashboard")).toBeVisible({ timeout: 120_000 });
    await expect(page.getByTestId("problem-type-badge")).toHaveText("Classification");
    await expect(page.getByTestId("detected-target-column")).toHaveText("species");
    await expect(page.getByTestId("detection-reasoning")).toBeVisible();
    await expect(page.getByTestId("best-model-name")).not.toBeEmpty();
    await expect(page.getByTestId("best-model-primary-metric")).not.toBeEmpty();

    // URL carries ?job=<uuid>; reload restores results & Predict form
    expect(page.url()).toMatch(/\?job=[0-9a-f-]+/i);
    await page.reload();
    await expect(page.getByTestId("result-dashboard")).toBeVisible();
    await expect(page.getByTestId("predict-section")).toBeVisible();

    // Fill Predict form for Iris
    await page.getByLabel("sepal_length").fill("5.1");
    await page.getByLabel("sepal_width").fill("3.5");
    await page.getByLabel("petal_length").fill("1.4");
    await page.getByLabel("petal_width").fill("0.2");
    await page.getByTestId("predict-submit-button").click();

    await expect(page.getByTestId("predict-output")).toBeVisible();
    await expect(page.getByTestId("predict-value")).toHaveText("setosa");
    await expect(page.getByTestId("predict-confidence")).toContainText("%");

    // Audit rendered DOM for zero emojis
    const bodyText = await page.evaluate(() => document.body.innerText);
    expect(EMOJI_REGEX.test(bodyText)).toBe(false);

    // Light Desktop screenshot
    await page.screenshot({
      path: path.join(screenshotsDir, "iris_desktop_light.png"),
      fullPage: true,
    });

    // Dark Desktop screenshot
    await page.getByTestId("dark-mode-toggle").click();
    await page.waitForTimeout(220);
    await page.screenshot({
      path: path.join(screenshotsDir, "iris_desktop_dark.png"),
      fullPage: true,
    });

    // Dark Mobile screenshot
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(100);
    await page.screenshot({
      path: path.join(screenshotsDir, "iris_mobile_dark.png"),
      fullPage: true,
    });

    // Light Mobile screenshot
    await page.getByTestId("dark-mode-toggle").click();
    await page.waitForTimeout(220);
    await page.screenshot({
      path: path.join(screenshotsDir, "iris_mobile_light.png"),
      fullPage: true,
    });
  });

  test("regression workflow and live numeric prediction", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.goto("/");

    await page
      .getByTestId("csv-file-input")
      .setInputFiles(path.join(repoRoot, "sample_data", "diabetes_regression.csv"));

    await expect(page.getByTestId("selected-file-name")).toHaveText("diabetes_regression.csv");
    await page.getByTestId("start-analysis-button").click();

    await expect(page.getByTestId("result-dashboard")).toBeVisible({ timeout: 120_000 });
    await expect(page.getByTestId("problem-type-badge")).toHaveText("Regression");
    await expect(page.getByTestId("detected-target-column")).toHaveText("disease_progression");
    await expect(page.getByTestId("best-model-name")).not.toBeEmpty();
    await expect(page.getByTestId("predict-section")).toBeVisible();

    // Fill all numeric inputs using their median placeholder values
    const numInputs = page.locator('[data-testid="predict-section"] input[type="number"]');
    const count = await numInputs.count();
    expect(count).toBe(10);
    for (let i = 0; i < count; i++) {
      const placeholder = (await numInputs.nth(i).getAttribute("placeholder")) ?? "0";
      await numInputs.nth(i).fill(placeholder);
    }

    await page.getByTestId("predict-submit-button").click();
    await expect(page.getByTestId("predict-output")).toBeVisible();
    const predText = (await page.getByTestId("predict-value").innerText()).trim();
    expect(Number.isFinite(Number(predText))).toBe(true);

    const bodyText = await page.evaluate(() => document.body.innerText);
    expect(EMOJI_REGEX.test(bodyText)).toBe(false);

    await page.screenshot({
      path: path.join(screenshotsDir, "diabetes_desktop_light.png"),
      fullPage: true,
    });
    await page.getByTestId("dark-mode-toggle").click();
    await page.waitForTimeout(220);
    await page.screenshot({
      path: path.join(screenshotsDir, "diabetes_desktop_dark.png"),
      fullPage: true,
    });
  });
});
