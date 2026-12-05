import React, { useEffect, useMemo, useState } from "react";
import { AlertCircle, ArrowUpDown, ChevronDown, Minus, RotateCcw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AutoMLResult, F1Average, LeaderboardEntry } from "../types/automl";

interface ResultDashboardProps {
  result: AutoMLResult;
  f1Average: F1Average;
  onReset: () => void;
}

type SortField = "rank" | "model" | "primary" | "secondary" | "cv_score" | "train_seconds";

function formatMetric(value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(4);
}

function useCountUp(target: number | undefined, durationMs = 240): number | undefined {
  const [display, setDisplay] = useState<number | undefined>(target);

  useEffect(() => {
    if (target === undefined || !Number.isFinite(target)) {
      setDisplay(target);
      return;
    }
    const reduced =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      setDisplay(target);
      return;
    }

    let rafId = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(target * eased);
      if (progress < 1) {
        rafId = requestAnimationFrame(tick);
      } else {
        setDisplay(target);
      }
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [target, durationMs]);

  return display;
}

export const ResultDashboard: React.FC<ResultDashboardProps> = ({
  result,
  f1Average,
  onReset,
}) => {
  const isClassification = result.problem_type === "classification";
  const primaryMetricKey = isClassification
    ? f1Average === "macro"
      ? "f1_macro"
      : "f1"
    : "r2";
  const primaryMetricLabel = isClassification ? "F1" : "R2";
  const secondaryMetricKey = isClassification ? "accuracy" : "rmse";
  const secondaryMetricLabel = isClassification ? "Accuracy" : "RMSE";

  const [sortField, setSortField] = useState<SortField>("rank");
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [reportOpen, setReportOpen] = useState<boolean>(false);

  const rawPrimaryValue = result.best_model.metrics[primaryMetricKey];
  const animatedPrimaryValue = useCountUp(rawPrimaryValue);

  const rankedEntries = useMemo(
    () =>
      result.leaderboard.map((entry, idx) => ({
        ...entry,
        originalRank: idx + 1,
      })),
    [result.leaderboard]
  );

  const sortedLeaderboard = useMemo(() => {
    const copy = [...rankedEntries];
    copy.sort((a, b) => {
      let cmp = 0;
      if (sortField === "rank") cmp = a.originalRank - b.originalRank;
      else if (sortField === "model") cmp = a.model.localeCompare(b.model);
      else if (sortField === "primary")
        cmp = (a.metrics[primaryMetricKey] ?? -Infinity) - (b.metrics[primaryMetricKey] ?? -Infinity);
      else if (sortField === "secondary")
        cmp = (a.metrics[secondaryMetricKey] ?? -Infinity) - (b.metrics[secondaryMetricKey] ?? -Infinity);
      else if (sortField === "cv_score") cmp = a.cv_score - b.cv_score;
      else if (sortField === "train_seconds") cmp = a.train_seconds - b.train_seconds;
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

  const chartData = useMemo(
    () =>
      result.leaderboard
        .filter((item: LeaderboardEntry) => item.status === "ok")
        .map((item: LeaderboardEntry) => ({
          name: item.model.replace(" Regressor", ""),
          fullModel: item.model,
          score: Number((item.metrics[primaryMetricKey] ?? 0).toFixed(4)),
        })),
    [result.leaderboard, primaryMetricKey]
  );

  const secondaryMetrics = isClassification
    ? [
        { label: "Accuracy", value: formatMetric(result.best_model.metrics.accuracy) },
        { label: "Precision", value: formatMetric(result.best_model.metrics.precision) },
        { label: "Recall", value: formatMetric(result.best_model.metrics.recall) },
        { label: "ROC-AUC", value: formatMetric(result.best_model.metrics.roc_auc) },
      ]
    : [
        { label: "RMSE", value: formatMetric(result.best_model.metrics.rmse) },
        { label: "MAE", value: formatMetric(result.best_model.metrics.mae) },
        { label: "Rows", value: String(result.dataset_info.rows) },
        { label: "Columns", value: String(result.dataset_info.columns) },
      ];

  return (
    <section data-testid="result-dashboard" className="animate-fade-rise space-y-4">
      {/* Top summary header: problem type pill, target name, reasoning, Reset */}
      <div className="card-surface p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <span
              data-testid="problem-type-badge"
              className="inline-flex items-center rounded-md border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2.5 py-0.5 text-xs font-semibold text-[var(--fg)]"
            >
              {isClassification ? "Classification" : "Regression"}
            </span>
            <span className="text-xs text-[var(--fg-muted)]">Target</span>
            <span
              data-testid="detected-target-column"
              className="rounded-md border border-[var(--border)] bg-[var(--surface-subtle)] px-2 py-0.5 text-xs font-semibold text-[var(--fg)]"
            >
              {result.target_column}
            </span>
            <span className="inline-flex items-center rounded-md border border-[var(--border)] px-2 py-0.5 text-xs text-[var(--fg-muted)]">
              Done
            </span>
          </div>

          <button
            type="button"
            onClick={onReset}
            data-testid="analyze-another-button"
            className="interactive-control inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] px-3 py-1.5 text-xs font-semibold text-[var(--fg)] hover:border-[var(--border-strong)] hover:bg-[var(--surface-subtle)]"
          >
            <RotateCcw size={16} strokeWidth={1.5} />
            <span>Reset</span>
          </button>
        </div>

        {result.reasoning && (
          <p data-testid="detection-reasoning" className="mt-3 text-xs text-[var(--fg-muted)]">
            {result.reasoning}
          </p>
        )}

        {result.warnings.length > 0 && (
          <div data-testid="warnings-banner" className="mt-3 space-y-1.5 border-t border-[var(--border)] pt-3">
            {result.warnings.map((warn, idx) => (
              <div
                key={idx}
                className="flex items-center gap-2 rounded-lg bg-[var(--warn-subtle)] px-3 py-1.5 text-xs text-[var(--warn)]"
              >
                <AlertCircle size={16} strokeWidth={1.5} className="shrink-0" />
                <span>{warn}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Best Model + Main Metric Cards */}
      <div className="grid gap-4 sm:grid-cols-2">
        <div
          className="card-surface p-6"
          style={{ borderColor: "var(--accent)" }}
        >
          <p className="text-xs font-semibold text-[var(--accent)]">Best model</p>
          <p
            data-testid="best-model-name"
            className="mt-2 text-xl font-semibold tracking-tight text-[var(--fg)]"
          >
            {result.best_model.name}
          </p>
          <div className="tabular-nums mt-4 flex items-center gap-4 text-xs text-[var(--fg-muted)]">
            <span>{`Rows ${result.dataset_info.rows}`}</span>
            <span>{`Columns ${result.dataset_info.columns}`}</span>
          </div>
        </div>

        <div className="card-surface p-6">
          <p className="text-xs font-semibold text-[var(--fg-muted)]">{primaryMetricLabel}</p>
          <p
            data-testid="best-model-primary-metric"
            className="tabular-nums mt-1 text-3xl font-semibold tracking-tight text-[var(--fg)]"
          >
            {formatMetric(animatedPrimaryValue)}
          </p>
          <div className="mt-4 grid grid-cols-2 gap-3 border-t border-[var(--border)] pt-3 sm:grid-cols-4">
            {secondaryMetrics.map((m) => (
              <div key={m.label}>
                <p className="text-[11px] text-[var(--fg-muted)]">{m.label}</p>
                <p className="tabular-nums text-xs font-semibold text-[var(--fg)]">{m.value}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Leaderboard Card: Minimal Chart + Sortable Table */}
      <div className="card-surface space-y-5 p-6">
        <h2 className="text-sm font-semibold text-[var(--fg)]">Leaderboard</h2>

        {chartData.length > 0 && (
          <div className="h-52 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 4, right: 8, left: -12, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis
                  dataKey="name"
                  angle={-24}
                  textAnchor="end"
                  interval={0}
                  height={48}
                  tick={{ fontSize: 11, fill: "var(--fg-muted)" }}
                  axisLine={{ stroke: "var(--border)" }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: "var(--fg-muted)" }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: "var(--surface-subtle)" }}
                  contentStyle={{
                    backgroundColor: "var(--surface)",
                    borderColor: "var(--border)",
                    borderRadius: "8px",
                    fontSize: "12px",
                    color: "var(--fg)",
                  }}
                />
                <Bar dataKey="score" name={primaryMetricLabel} radius={[4, 4, 0, 0]}>
                  {chartData.map((entry, idx) => (
                    <Cell
                      key={entry.fullModel}
                      fill={idx === 0 ? "var(--accent)" : "var(--border-strong)"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        <div className="overflow-x-auto rounded-lg border border-[var(--border)]">
          <table
            data-testid="leaderboard-table"
            className="min-w-full divide-y divide-[var(--border)] text-left text-xs"
          >
            <thead className="bg-[var(--surface-subtle)] text-[var(--fg-muted)]">
              <tr>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => handleSort("rank")}
                    className="inline-flex items-center gap-1 hover:text-[var(--fg)]"
                  >
                    <span>#</span>
                    <ArrowUpDown size={12} strokeWidth={1.5} />
                  </button>
                </th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => handleSort("model")}
                    className="inline-flex items-center gap-1 hover:text-[var(--fg)]"
                  >
                    <span>Model</span>
                    <ArrowUpDown size={12} strokeWidth={1.5} />
                  </button>
                </th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => handleSort("primary")}
                    className="inline-flex items-center gap-1 hover:text-[var(--fg)]"
                  >
                    <span>{primaryMetricLabel}</span>
                    <ArrowUpDown size={12} strokeWidth={1.5} />
                  </button>
                </th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => handleSort("secondary")}
                    className="inline-flex items-center gap-1 hover:text-[var(--fg)]"
                  >
                    <span>{secondaryMetricLabel}</span>
                    <ArrowUpDown size={12} strokeWidth={1.5} />
                  </button>
                </th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => handleSort("cv_score")}
                    className="inline-flex items-center gap-1 hover:text-[var(--fg)]"
                  >
                    <span>CV</span>
                    <ArrowUpDown size={12} strokeWidth={1.5} />
                  </button>
                </th>
                <th className="px-3 py-2.5 font-semibold">
                  <button
                    type="button"
                    onClick={() => handleSort("train_seconds")}
                    className="inline-flex items-center gap-1 hover:text-[var(--fg)]"
                  >
                    <span>Time</span>
                    <ArrowUpDown size={12} strokeWidth={1.5} />
                  </button>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {sortedLeaderboard.map((row) => {
                const isBest = row.originalRank === 1 && row.status === "ok";
                return (
                  <tr
                    key={row.model}
                    style={isBest ? { backgroundColor: "var(--accent-subtle)" } : undefined}
                  >
                    <td className="tabular-nums px-3 py-2.5 text-[var(--fg-muted)]">
                      {row.originalRank}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 font-semibold text-[var(--fg)]">
                      {row.model}
                    </td>
                    <td
                      className={`tabular-nums px-3 py-2.5 font-semibold ${
                        isBest ? "text-[var(--accent)]" : "text-[var(--fg)]"
                      }`}
                    >
                      {formatMetric(row.metrics[primaryMetricKey])}
                    </td>
                    <td className="tabular-nums px-3 py-2.5 text-[var(--fg-muted)]">
                      {formatMetric(row.metrics[secondaryMetricKey])}
                    </td>
                    <td className="tabular-nums px-3 py-2.5 text-[var(--fg-muted)]">
                      {row.status === "ok" ? row.cv_score.toFixed(4) : "—"}
                    </td>
                    <td className="tabular-nums px-3 py-2.5 text-[var(--fg-muted)]">
                      {`${row.train_seconds.toFixed(2)}s`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Feature Importance Card */}
      <div className="card-surface p-6">
        <h2 className="mb-4 text-sm font-semibold text-[var(--fg)]">Feature importance</h2>
        {result.feature_importance.length > 0 ? (
          <div className="space-y-2.5">
            {result.feature_importance.map((item) => {
              const pct = Math.max(0, Math.min(100, item.importance * 100));
              return (
                <div key={item.feature} className="grid grid-cols-[minmax(120px,180px)_1fr_56px] items-center gap-3 text-xs">
                  <span className="truncate text-[var(--fg)]">{item.feature}</span>
                  <div className="h-2 overflow-hidden rounded-full bg-[var(--surface-subtle)]">
                    <div
                      className="h-full rounded-full bg-[var(--fg-muted)]"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="tabular-nums text-right text-[var(--fg-muted)]">
                    {item.importance.toFixed(3)}
                  </span>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="flex items-center gap-2 py-4 text-xs text-[var(--fg-muted)]">
            <Minus size={16} strokeWidth={1.5} />
            <span>No data</span>
          </div>
        )}
      </div>

      {/* Collapsible Preprocessing Card */}
      <div className="card-surface">
        <button
          type="button"
          onClick={() => setReportOpen(!reportOpen)}
          aria-expanded={reportOpen}
          data-testid="preprocessing-report-toggle"
          className="interactive-control flex w-full items-center justify-between px-6 py-4 text-left"
        >
          <span className="text-sm font-semibold text-[var(--fg)]">Preprocessing</span>
          <ChevronDown
            size={16}
            strokeWidth={1.5}
            className={`text-[var(--fg-muted)] transition-transform duration-150 ${
              reportOpen ? "rotate-180" : ""
            }`}
          />
        </button>

        {reportOpen && (
          <div className="border-t border-[var(--border)] px-6 py-4">
            <ul className="space-y-1.5 text-xs text-[var(--fg-muted)]">
              {result.preprocessing_report.map((line, i) => (
                <li key={i}>{line}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </section>
  );
};
