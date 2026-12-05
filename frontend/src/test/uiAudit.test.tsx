import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import { render } from "@testing-library/react";
import App from "../App";
import { ProgressPanel } from "../components/ProgressPanel";
import { ResultDashboard } from "../components/ResultDashboard";
import { PredictSection } from "../components/PredictSection";
import type { AutoMLResult, ModelSchema } from "../types/automl";

const EMOJI_REGEX = /\p{Extended_Pictographic}/u;

const ALLOWED_STATIC_COPY = new Set([
  "AutoML",
  "Upload CSV",
  "Drop CSV or browse",
  "Target",
  "Auto",
  "Analyze",
  "Reset",
  "Queued",
  "Running",
  "Done",
  "Failed",
  "Classification",
  "Regression",
  "Best model",
  "Leaderboard",
  "Feature importance",
  "Preprocessing",
  "Predict",
  "Prediction",
  "Confidence",
  "Value",
  "Clear",
  "Expired",
  "Retry",
  "No data",
  "#",
  "Model",
  "CV",
  "Time",
  "F1",
  "Accuracy",
  "Precision",
  "Recall",
  "ROC-AUC",
  "R2",
  "RMSE",
  "MAE",
  "Rows",
  "Columns",
  "Enter a number",
  "Select an option",
  "Required",
  "—",
]);

function walkFiles(dir: string): string[] {
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "test" || entry.name === "node_modules") continue;
      results.push(...walkFiles(full));
    } else if (/\.(ts|tsx|css|html)$/.test(entry.name)) {
      results.push(full);
    }
  }
  return results;
}

function collectVisibleTextNodes(root: HTMLElement): string[] {
  const texts: string[] = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let node: Node | null = walker.nextNode();
  while (node) {
    const parent = node.parentElement;
    if (parent && parent.tagName !== "SCRIPT" && parent.tagName !== "STYLE") {
      const val = (node.textContent ?? "").trim();
      if (val) texts.push(val);
    }
    node = walker.nextNode();
  }
  return texts;
}

describe("UI Copy and Zero-Emoji Audit", () => {
  it("contains zero emoji characters across frontend source and index.html", () => {
    const frontendRoot = path.resolve(__dirname, "../..");
    const srcFiles = [
      ...walkFiles(path.join(frontendRoot, "src")),
      path.join(frontendRoot, "index.html"),
    ];

    for (const filePath of srcFiles) {
      const content = fs.readFileSync(filePath, "utf-8");
      expect(EMOJI_REGEX.test(content), `Emoji found in ${filePath}`).toBe(false);
    }
  });

  it("renders only allowed minimal UI copy and zero emojis across all views", () => {
    const sampleResult: AutoMLResult = {
      problem_type: "classification",
      target_column: "species",
      reasoning: "Target 'species' is non-numeric with 3 classes, so classification was selected.",
      dataset_info: { rows: 150, columns: 5, dropped_columns: [] },
      preprocessing_report: ["Stratified 80/20 split"],
      best_model: {
        name: "Random Forest",
        metrics: { f1: 0.9667, accuracy: 0.9667, precision: 0.9697, recall: 0.9667, roc_auc: 0.9967 },
      },
      leaderboard: [
        {
          model: "Random Forest",
          metrics: { f1: 0.9667, accuracy: 0.9667 },
          cv_score: 0.9583,
          train_seconds: 0.42,
          status: "ok",
        },
      ],
      feature_importance: [{ feature: "petal_length", importance: 0.55 }],
      warnings: [],
    };

    const sampleSchema: ModelSchema = {
      problem_type: "classification",
      target_column: "species",
      classes: ["setosa", "versicolor", "virginica"],
      features: [
        { name: "petal_length", type: "numeric", min: 1, max: 6.9, median: 4.35, step: 0.01, nullable: false },
      ],
    };

    const dynamicAllowed = new Set([
      sampleResult.target_column,
      sampleResult.reasoning,
      "Random Forest",
      "petal_length",
      "dataset.csv",
      "1 – 6.9",
      "Rows 150",
      "Columns 5",
    ]);

    const appView = render(<App />);
    const progressView = render(
      <ProgressPanel fileName="dataset.csv" status="running" progressMessage="Running" onCancel={vi.fn()} />
    );
    const resultView = render(
      <ResultDashboard result={sampleResult} f1Average="weighted" onReset={vi.fn()} />
    );
    const predictView = render(
      <PredictSection
        jobId="11111111-1111-4111-8111-111111111111"
        schema={sampleSchema}
        onReset={vi.fn()}
      />
    );

    const allContainers = [
      appView.container,
      progressView.container,
      resultView.container,
      predictView.container,
    ];

    for (const container of allContainers) {
      const texts = collectVisibleTextNodes(container);
      for (const text of texts) {
        expect(EMOJI_REGEX.test(text), `Emoji found in DOM text: ${text}`).toBe(false);
        const isNumericOrMetric = /^-?\d+(\.\d+)?(s|%)?$/.test(text);
        const isAllowed =
          ALLOWED_STATIC_COPY.has(text) || dynamicAllowed.has(text) || isNumericOrMetric;
        expect(isAllowed, `Unexpected UI copy outside allowed list: "${text}"`).toBe(true);
      }
    }
  });
});
