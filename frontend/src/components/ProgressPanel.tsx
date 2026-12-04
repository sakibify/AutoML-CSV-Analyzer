import React, { useEffect, useState } from "react";
import { Loader2, StopCircle } from "lucide-react";
import type { JobStatus } from "../types/automl";

interface ProgressPanelProps {
  jobId: string;
  fileName: string;
  status: JobStatus;
  progressMessage: string;
  onCancel: () => void;
}

const PIPELINE_STEPS = [
  "Detect target & problem type",
  "80/20 split & leak-free preprocessing",
  "Train & cross-validate models",
  "Tune top 2 models (RandomizedSearchCV)",
  "Rank & extract feature importances",
];

function inferActiveStage(progress: string): number {
  const text = progress.toLowerCase();
  if (text.includes("feature importance") || text.includes("completed")) return 4;
  if (text.includes("tuning")) return 3;
  if (text.includes("training ")) return 2;
  if (text.includes("splitting") || text.includes("preprocessing")) return 1;
  return 0;
}

export const ProgressPanel: React.FC<ProgressPanelProps> = ({
  jobId,
  fileName,
  status,
  progressMessage,
  onCancel,
}) => {
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  useEffect(() => {
    const timer = window.setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, []);

  const currentStage = inferActiveStage(progressMessage);

  return (
    <div
      data-testid="progress-panel"
      className="mx-auto max-w-2xl rounded-2xl border border-slate-200 bg-white p-8 shadow-sm dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex flex-col items-center text-center">
        <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600 dark:bg-indigo-950/60 dark:text-indigo-400">
          <Loader2 className="h-8 w-8 animate-spin" />
        </div>

        <span className="mt-4 inline-flex items-center rounded-full bg-indigo-100 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300">
          {status === "queued" ? "Queued" : "Running on Backend Server"} • {elapsedSeconds}s
        </span>

        <h2 className="mt-3 text-xl font-bold text-slate-900 dark:text-white">
          Analyzing {fileName}
        </h2>

        <p
          data-testid="live-progress-message"
          className="mt-2 text-sm font-medium text-indigo-600 dark:text-indigo-400"
        >
          {progressMessage || "Initializing ML pipeline..."}
        </p>

        <p className="mt-1 text-xs text-slate-400 dark:text-slate-500">Job ID: {jobId}</p>
      </div>

      {/* Stage Checklist */}
      <div className="mt-7 space-y-2.5 border-t border-slate-100 pt-6 dark:border-slate-800">
        {PIPELINE_STEPS.map((label, idx) => {
          const isDone = idx < currentStage;
          const isCurrent = idx === currentStage;
          return (
            <div
              key={label}
              className={`flex items-center gap-3 rounded-xl px-3.5 py-2 text-sm ${
                isCurrent
                  ? "bg-indigo-50/80 font-semibold text-indigo-900 dark:bg-indigo-950/40 dark:text-indigo-200"
                  : isDone
                    ? "text-emerald-700 dark:text-emerald-400"
                    : "text-slate-400 dark:text-slate-500"
              }`}
            >
              <span
                className={`flex h-5 w-5 items-center justify-center rounded-full text-xs font-bold ${
                  isDone
                    ? "bg-emerald-500 text-white"
                    : isCurrent
                      ? "bg-indigo-600 text-white"
                      : "border border-slate-300 dark:border-slate-700"
                }`}
              >
                {isDone ? "✓" : idx + 1}
              </span>
              <span>{label}</span>
            </div>
          );
        })}
      </div>

      <div className="mt-7 flex justify-center">
        <button
          type="button"
          onClick={onCancel}
          data-testid="cancel-job-button"
          className="inline-flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-5 py-2.5 text-sm font-semibold text-rose-700 transition hover:bg-rose-100 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300 dark:hover:bg-rose-900/50"
        >
          <StopCircle className="h-4 w-4" />
          Cancel &amp; Reset
        </button>
      </div>
    </div>
  );
};
