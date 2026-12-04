import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpDown,
  Award,
  BarChart3,
  ChevronDown,
  ChevronUp,
  Layers,
  RotateCcw,
  Sparkles,
  Target,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AutoMLResult, F1Average, LeaderboardEntry } from "../types/automl";

interface ResultDashboardProps {
  result: AutoMLResult;
  fileName: string;
  f1Average: F1Average;
  onReset: () => void;
}

type SortField = "rank" | "model" | "primary" | "secondary" | "cv_score" | "train_seconds";

function formatMetric(value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(4);
}

export const ResultDashboard: React.FC<ResultDashboardProps> = ({
  result,
  fileName,
  f1Average,
  onReset,
}) => {
  const isClassification = result.problem_type === "classification";
  const primaryMetricKey = isClassification
    ? f1Average === "macro"
      ? "f1_macro"
      : "f1"
    : "r2";
  const primaryMetricLabel = isClassification
    ? f1Average === "macro"
      ? "Macro F1"
      : "Weighted F1"
    : "R² Score";
  const secondaryMetricKey = isClassification ? "accuracy" : "rmse";
  const secondaryMetricLabel = isClassification ? "Accuracy" : "RMSE";

  const [sortField, setSortField] = useState<SortField>("rank");
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [reportOpen, setReportOpen] = useState<boolean>(false);

  const rankedEntries = useMemo(() => {
    return result.leaderboard.map((entry, idx) => ({
      ...entry,
      originalRank: idx + 1,
    }));
  }, [result.leaderboard]);

  const sortedLeaderboard = useMemo(() => {
    const copy = [...rankedEntries];
    copy.sort((a, b) => {
      let cmp = 0;
      if (sortField === "rank") {
        cmp = a.originalRank - b.originalRank;
      } else if (sortField === "model") {
        cmp = a.model.localeCompare(b.model);
      } else if (sortField === "primary") {
        const av = a.metrics[primaryMetricKey] ?? -Infinity;
        const bv = b.metrics[primaryMetricKey] ?? -Infinity;
        cmp = av - bv;
      } else if (sortField === "secondary") {
        const av = a.metrics[secondaryMetricKey] ?? -Infinity;
        const bv = b.metrics[secondaryMetricKey] ?? -Infinity;
        cmp = av - bv;
      } else if (sortField === "cv_score") {
        cmp = a.cv_score - b.cv_score;
      } else if (sortField === "train_seconds") {
        cmp = a.train_seconds - b.train_seconds;
      }
      return sortAsc ? cmp : -cmp;
    });
    return copy;
  }, [rankedEntries, sortField, sortAsc, primaryMetricKey, secondaryMetricKey]);

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc(!sortAsc);
    } else {
      setSortField(field);
      setSortAsc(field === "rank" || field === "model" || field === "train_seconds");
    }
  };

  const modelChartData = useMemo(() => {
    return result.leaderboard
      .filter((item: LeaderboardEntry) => item.status === "ok")
      .map((item: LeaderboardEntry) => ({
        name: item.model.replace(" Regressor", ""),
        fullModel: item.model,
        testScore: Number((item.metrics[primaryMetricKey] ?? 0).toFixed(4)),
        cvScore: Number(item.cv_score.toFixed(4)),
      }));
  }, [result.leaderboard, primaryMetricKey]);

  const bestPrimaryValue = result.best_model.metrics[primaryMetricKey];

  return (
    <div data-testid="result-dashboard" className="space-y-6">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-200 bg-white px-6 py-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Completed Analysis
          </p>
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">{fileName}</h2>
        </div>
        <button
          type="button"
          onClick={onReset}
          data-testid="analyze-another-button"
          className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-500"
        >
          <RotateCcw className="h-4 w-4" />
          Analyze Another CSV
        </button>
      </div>

      {/* Warnings Banner */}
      {result.warnings.length > 0 && (
        <div
          data-testid="warnings-banner"
          className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-amber-950 dark:border-amber-900/60 dark:bg-amber-950/35 dark:text-amber-200"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" />
            <div className="space-y-1 text-sm">
              <p className="font-semibold">Dataset &amp; Evaluation Notices</p>
              <ul className="list-disc space-y-1 pl-5 opacity-95">
                {result.warnings.map((warn, idx) => (
                  <li key={idx}>{warn}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}

      {/* Hero Cards: Problem Type + Best Model */}
      <div className="grid gap-6 lg:grid-cols-2">
        {/* Card 1: Detected Problem Type */}
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between gap-3">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              <Target className="h-4 w-4 text-indigo-500" />
              Detected Problem Type
            </span>
            <span
              data-testid="problem-type-badge"
              className={`inline-flex items-center rounded-full px-3.5 py-1 text-xs font-bold uppercase tracking-wide ${
                isClassification
                  ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300"
                  : "bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-300"
              }`}
            >
              {isClassification ? "Classification" : "Regression"}
            </span>
          </div>

          <div className="mt-4 flex flex-wrap items-baseline gap-3">
            <h3 className="text-2xl font-extrabold capitalize text-slate-900 dark:text-white">
              {result.problem_type}
            </h3>
            <span className="rounded-lg bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
              Target:{" "}
              <strong data-testid="detected-target-column" className="text-indigo-600 dark:text-indigo-400">
                {result.target_column}
              </strong>
            </span>
          </div>

          <p className="mt-3 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            {result.reasoning}
          </p>

          <div className="mt-5 grid grid-cols-3 gap-3 border-t border-slate-100 pt-4 text-center dark:border-slate-800">
            <div className="rounded-xl bg-slate-50 p-2.5 dark:bg-slate-800/60">
              <p className="text-xs text-slate-500 dark:text-slate-400">Rows</p>
              <p className="text-base font-bold text-slate-900 dark:text-white">
                {result.dataset_info.rows.toLocaleString()}
              </p>
            </div>
            <div className="rounded-xl bg-slate-50 p-2.5 dark:bg-slate-800/60">
              <p className="text-xs text-slate-500 dark:text-slate-400">Columns</p>
              <p className="text-base font-bold text-slate-900 dark:text-white">
                {result.dataset_info.columns}
              </p>
            </div>
            <div className="rounded-xl bg-slate-50 p-2.5 dark:bg-slate-800/60">
              <p className="text-xs text-slate-500 dark:text-slate-400">Dropped Cols</p>
              <p className="text-base font-bold text-slate-900 dark:text-white">
                {result.dataset_info.dropped_columns.length}
              </p>
            </div>
          </div>
        </div>

        {/* Card 2: Best Model */}
        <div className="rounded-2xl border border-indigo-200 bg-gradient-to-br from-indigo-50/70 via-white to-white p-6 shadow-sm dark:border-indigo-900/60 dark:from-indigo-950/30 dark:via-slate-900 dark:to-slate-900">
          <div className="flex items-center justify-between gap-3">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
              <Award className="h-4 w-4" />
              Best Performing Model
            </span>
            {result.best_model.tuned && (
              <span className="inline-flex items-center gap-1 rounded-full bg-indigo-600 px-3 py-0.5 text-xs font-semibold text-white">
                <Sparkles className="h-3 w-3" />
                RandomizedSearchCV Tuned
              </span>
            )}
          </div>

          <div className="mt-4 flex flex-wrap items-end justify-between gap-4">
            <div>
              <h3
                data-testid="best-model-name"
                className="text-2xl font-extrabold text-slate-900 dark:text-white"
              >
                {result.best_model.name}
              </h3>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Evaluated on held-out 20% test set
              </p>
            </div>
            <div className="text-right">
              <p className="text-xs font-semibold uppercase text-slate-500 dark:text-slate-400">
                {primaryMetricLabel}
              </p>
              <p
                data-testid="best-model-primary-metric"
                className="text-3xl font-black text-indigo-600 dark:text-indigo-400"
              >
                {formatMetric(bestPrimaryValue)}
              </p>
            </div>
          </div>

          {/* All Metrics Pills */}
          <div className="mt-5 grid grid-cols-2 gap-2.5 border-t border-slate-200/70 pt-4 sm:grid-cols-4 dark:border-slate-800">
            {isClassification ? (
              <>
                <div className="rounded-xl bg-white/90 p-2.5 shadow-sm ring-1 ring-slate-200/70 dark:bg-slate-800/70 dark:ring-slate-700">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">Accuracy</p>
                  <p className="text-sm font-bold text-slate-900 dark:text-white">
                    {formatMetric(result.best_model.metrics.accuracy)}
                  </p>
                </div>
                <div className="rounded-xl bg-white/90 p-2.5 shadow-sm ring-1 ring-slate-200/70 dark:bg-slate-800/70 dark:ring-slate-700">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">Precision</p>
                  <p className="text-sm font-bold text-slate-900 dark:text-white">
                    {formatMetric(result.best_model.metrics.precision)}
                  </p>
                </div>
                <div className="rounded-xl bg-white/90 p-2.5 shadow-sm ring-1 ring-slate-200/70 dark:bg-slate-800/70 dark:ring-slate-700">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">Recall</p>
                  <p className="text-sm font-bold text-slate-900 dark:text-white">
                    {formatMetric(result.best_model.metrics.recall)}
                  </p>
                </div>
                <div className="rounded-xl bg-white/90 p-2.5 shadow-sm ring-1 ring-slate-200/70 dark:bg-slate-800/70 dark:ring-slate-700">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">ROC-AUC</p>
                  <p className="text-sm font-bold text-slate-900 dark:text-white">
                    {formatMetric(result.best_model.metrics.roc_auc)}
                  </p>
                </div>
              </>
            ) : (
              <>
                <div className="rounded-xl bg-white/90 p-2.5 shadow-sm ring-1 ring-slate-200/70 dark:bg-slate-800/70 dark:ring-slate-700">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">R²</p>
                  <p className="text-sm font-bold text-slate-900 dark:text-white">
                    {formatMetric(result.best_model.metrics.r2)}
                  </p>
                </div>
                <div className="rounded-xl bg-white/90 p-2.5 shadow-sm ring-1 ring-slate-200/70 dark:bg-slate-800/70 dark:ring-slate-700">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">RMSE</p>
                  <p className="text-sm font-bold text-slate-900 dark:text-white">
                    {formatMetric(result.best_model.metrics.rmse)}
                  </p>
                </div>
                <div className="rounded-xl bg-white/90 p-2.5 shadow-sm ring-1 ring-slate-200/70 dark:bg-slate-800/70 dark:ring-slate-700">
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">MAE</p>
                  <p className="text-sm font-bold text-slate-900 dark:text-white">
                    {formatMetric(result.best_model.metrics.mae)}
                  </p>
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Charts Row: Model Comparison + Feature Importance */}
      <div className="grid gap-6 lg:grid-cols-2">
        {/* Model Comparison Chart */}
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-4 flex items-center gap-2">
            <BarChart3 className="h-5 w-5 text-indigo-500" />
            <h3 className="text-base font-bold text-slate-900 dark:text-white">
              Model Comparison ({primaryMetricLabel} vs CV)
            </h3>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelChartData} margin={{ top: 8, right: 16, left: 0, bottom: 42 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis
                  dataKey="name"
                  angle={-28}
                  textAnchor="end"
                  interval={0}
                  height={60}
                  tick={{ fontSize: 11, fill: "#64748b" }}
                />
                <YAxis tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip
                  contentStyle={{
                    borderRadius: "12px",
                    border: "1px solid #cbd5e1",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="testScore" name={`Test ${primaryMetricLabel}`} radius={[6, 6, 0, 0]}>
                  {modelChartData.map((entry, idx) => (
                    <Cell
                      key={entry.fullModel}
                      fill={idx === 0 ? "#4f46e5" : "#818cf8"}
                    />
                  ))}
                </Bar>
                <Bar dataKey="cvScore" name="Mean CV Score" fill="#10b981" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Feature Importance Chart */}
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-4 flex items-center gap-2">
            <Layers className="h-5 w-5 text-indigo-500" />
            <h3 className="text-base font-bold text-slate-900 dark:text-white">
              Top Feature Importances ({result.best_model.name})
            </h3>
          </div>
          {result.feature_importance.length > 0 ? (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={result.feature_importance}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 24, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                  <XAxis type="number" tick={{ fontSize: 11, fill: "#64748b" }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={125}
                    tick={{ fontSize: 11, fill: "#64748b" }}
                  />
                  <Tooltip
                    formatter={(val: number) => [`${(val * 100).toFixed(2)}%`, "Relative Importance"]}
                    contentStyle={{
                      borderRadius: "12px",
                      border: "1px solid #cbd5e1",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="importance" name="Importance" fill="#6366f1" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="py-12 text-center text-sm text-slate-500">
              Feature importances are not available for this estimator.
            </p>
          )}
        </div>
      </div>

      {/* Sortable Leaderboard Table */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-bold text-slate-900 dark:text-white">
            Model Leaderboard ({result.leaderboard.length} models evaluated)
          </h3>
          <span className="text-xs text-slate-500 dark:text-slate-400">
            Click any column header to sort
          </span>
        </div>

        <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
          <table
            data-testid="leaderboard-table"
            className="min-w-full divide-y divide-slate-200 text-left text-sm dark:divide-slate-800"
          >
            <thead className="bg-slate-50 text-xs uppercase tracking-wider text-slate-600 dark:bg-slate-800/80 dark:text-slate-300">
              <tr>
                <th
                  onClick={() => handleSort("rank")}
                  className="cursor-pointer whitespace-nowrap px-4 py-3 font-semibold hover:text-indigo-600"
                >
                  <span className="inline-flex items-center gap-1">
                    Rank <ArrowUpDown className="h-3 w-3" />
                  </span>
                </th>
                <th
                  onClick={() => handleSort("model")}
                  className="cursor-pointer whitespace-nowrap px-4 py-3 font-semibold hover:text-indigo-600"
                >
                  <span className="inline-flex items-center gap-1">
                    Model <ArrowUpDown className="h-3 w-3" />
                  </span>
                </th>
                <th
                  onClick={() => handleSort("primary")}
                  className="cursor-pointer whitespace-nowrap px-4 py-3 font-semibold hover:text-indigo-600"
                >
                  <span className="inline-flex items-center gap-1">
                    {primaryMetricLabel} <ArrowUpDown className="h-3 w-3" />
                  </span>
                </th>
                <th
                  onClick={() => handleSort("secondary")}
                  className="cursor-pointer whitespace-nowrap px-4 py-3 font-semibold hover:text-indigo-600"
                >
                  <span className="inline-flex items-center gap-1">
                    {secondaryMetricLabel} <ArrowUpDown className="h-3 w-3" />
                  </span>
                </th>
                {isClassification ? (
                  <>
                    <th className="whitespace-nowrap px-4 py-3 font-semibold">Precision</th>
                    <th className="whitespace-nowrap px-4 py-3 font-semibold">Recall</th>
                    <th className="whitespace-nowrap px-4 py-3 font-semibold">ROC-AUC</th>
                  </>
                ) : (
                  <th className="whitespace-nowrap px-4 py-3 font-semibold">MAE</th>
                )}
                <th
                  onClick={() => handleSort("cv_score")}
                  className="cursor-pointer whitespace-nowrap px-4 py-3 font-semibold hover:text-indigo-600"
                >
                  <span className="inline-flex items-center gap-1">
                    Mean CV <ArrowUpDown className="h-3 w-3" />
                  </span>
                </th>
                <th
                  onClick={() => handleSort("train_seconds")}
                  className="cursor-pointer whitespace-nowrap px-4 py-3 font-semibold hover:text-indigo-600"
                >
                  <span className="inline-flex items-center gap-1">
                    Time (s) <ArrowUpDown className="h-3 w-3" />
                  </span>
                </th>
                <th className="whitespace-nowrap px-4 py-3 font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white dark:divide-slate-800/60 dark:bg-slate-900">
              {sortedLeaderboard.map((row) => {
                const isWinner = row.originalRank === 1 && row.status === "ok";
                return (
                  <tr
                    key={row.model}
                    className={
                      isWinner
                        ? "bg-indigo-50/60 font-medium dark:bg-indigo-950/25"
                        : "hover:bg-slate-50 dark:hover:bg-slate-800/40"
                    }
                  >
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={`inline-flex h-6 w-6 items-center justify-center rounded-full text-xs font-bold ${
                          isWinner
                            ? "bg-indigo-600 text-white"
                            : "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300"
                        }`}
                      >
                        {row.originalRank}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-semibold text-slate-900 dark:text-white">
                      {row.model}
                      {row.tuned && (
                        <span className="ml-2 rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold uppercase text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300">
                          Tuned
                        </span>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-bold text-indigo-600 dark:text-indigo-400">
                      {formatMetric(row.metrics[primaryMetricKey])}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-slate-700 dark:text-slate-300">
                      {formatMetric(row.metrics[secondaryMetricKey])}
                    </td>
                    {isClassification ? (
                      <>
                        <td className="whitespace-nowrap px-4 py-3 text-slate-700 dark:text-slate-300">
                          {formatMetric(row.metrics.precision)}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 text-slate-700 dark:text-slate-300">
                          {formatMetric(row.metrics.recall)}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 text-slate-700 dark:text-slate-300">
                          {formatMetric(row.metrics.roc_auc)}
                        </td>
                      </>
                    ) : (
                      <td className="whitespace-nowrap px-4 py-3 text-slate-700 dark:text-slate-300">
                        {formatMetric(row.metrics.mae)}
                      </td>
                    )}
                    <td className="whitespace-nowrap px-4 py-3 text-slate-700 dark:text-slate-300">
                      {row.status === "ok" ? row.cv_score.toFixed(4) : "—"}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-slate-600 dark:text-slate-400">
                      {row.train_seconds.toFixed(2)}s
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                          row.status === "ok"
                            ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300"
                            : row.status === "timed_out"
                              ? "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300"
                              : "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300"
                        }`}
                      >
                        {row.status}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Diagnostic Visual: Confusion Matrix (Classification) OR Predicted vs Actual (Regression) */}
      {isClassification && result.confusion_matrix && result.confusion_matrix.labels.length <= 15 && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="mb-1 text-base font-bold text-slate-900 dark:text-white">
            Test Set Confusion Matrix ({result.best_model.name})
          </h3>
          <p className="mb-4 text-xs text-slate-500 dark:text-slate-400">
            Rows show true labels; columns show predicted labels.
          </p>
          <div className="overflow-x-auto">
            <table className="border-collapse text-center text-xs">
              <thead>
                <tr>
                  <th className="p-2 text-left text-slate-500 dark:text-slate-400">Actual \ Pred</th>
                  {result.confusion_matrix.labels.map((lbl) => (
                    <th
                      key={lbl}
                      className="border border-slate-200 bg-slate-50 px-3.5 py-2 font-semibold text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      {lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.confusion_matrix.matrix.map((rowVals, rIdx) => (
                  <tr key={result.confusion_matrix!.labels[rIdx]}>
                    <th className="border border-slate-200 bg-slate-50 px-3.5 py-2 text-left font-semibold text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200">
                      {result.confusion_matrix!.labels[rIdx]}
                    </th>
                    {rowVals.map((val, cIdx) => {
                      const isDiag = rIdx === cIdx;
                      return (
                        <td
                          key={cIdx}
                          className={`border border-slate-200 px-4 py-2.5 font-mono text-sm dark:border-slate-700 ${
                            isDiag && val > 0
                              ? "bg-indigo-100 font-bold text-indigo-900 dark:bg-indigo-950/80 dark:text-indigo-200"
                              : "text-slate-600 dark:text-slate-400"
                          }`}
                        >
                          {val}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {!isClassification && result.predictions_sample && result.predictions_sample.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="mb-1 text-base font-bold text-slate-900 dark:text-white">
            Predicted vs. Actual Sample ({result.best_model.name})
          </h3>
          <p className="mb-4 text-xs text-slate-500 dark:text-slate-400">
            Held-out test set predictions ({result.predictions_sample.length} sampled test points)
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis
                  type="number"
                  dataKey="actual"
                  name="Actual"
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  label={{ value: "Actual Target", position: "insideBottom", offset: -10, fontSize: 12 }}
                />
                <YAxis
                  type="number"
                  dataKey="predicted"
                  name="Predicted"
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  label={{ value: "Predicted", angle: -90, position: "insideLeft", fontSize: 12 }}
                />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                <Scatter name="Test Samples" data={result.predictions_sample} fill="#4f46e5" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Collapsible Preprocessing Report */}
      <div className="rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <button
          type="button"
          onClick={() => setReportOpen(!reportOpen)}
          data-testid="preprocessing-report-toggle"
          className="flex w-full items-center justify-between px-6 py-4 text-left"
        >
          <div>
            <h3 className="text-base font-bold text-slate-900 dark:text-white">
              Preprocessing &amp; Pipeline Report
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {result.preprocessing_report.length} automated steps • Fit strictly on 80% training split
            </p>
          </div>
          {reportOpen ? (
            <ChevronUp className="h-5 w-5 text-slate-500" />
          ) : (
            <ChevronDown className="h-5 w-5 text-slate-500" />
          )}
        </button>

        {reportOpen && (
          <div className="space-y-4 border-t border-slate-100 px-6 py-5 text-sm dark:border-slate-800">
            {result.dataset_info.dropped_columns.length > 0 && (
              <div>
                <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Dropped Columns
                </p>
                <div className="flex flex-wrap gap-2">
                  {result.dataset_info.dropped_columns.map((col) => (
                    <span
                      key={col}
                      className="rounded-lg bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-700 dark:bg-slate-800 dark:text-slate-300"
                    >
                      {col}
                    </span>
                  ))}
                </div>
              </div>
            )}

            <ul className="space-y-2 text-slate-700 dark:text-slate-300">
              {result.preprocessing_report.map((line, i) => (
                <li key={i} className="flex items-start gap-2.5">
                  <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-indigo-500" />
                  <span>{line}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
};
