import React from "react";
import { RotateCcw } from "lucide-react";
import type { JobStatus } from "../types/automl";

interface ProgressPanelProps {
  fileName: string;
  status: JobStatus;
  progressMessage: string;
  onCancel: () => void;
}

function estimateProgressPercent(status: JobStatus, progress: string): number {
  if (status === "queued") return 12;
  const text = progress.toLowerCase();
  if (text.includes("completed")) return 100;
  if (text.includes("feature importance")) return 90;
  if (text.includes("tuning")) return 75;
  const match = text.match(/\((\d+)\s*\/\s*(\d+)\)/);
  if (match) {
    const cur = Number(match[1]);
    const total = Math.max(1, Number(match[2]));
    return Math.min(70, Math.round(25 + (cur / total) * 45));
  }
  if (text.includes("splitting") || text.includes("preprocessing")) return 22;
  return 18;
}

export const ProgressPanel: React.FC<ProgressPanelProps> = ({
  fileName,
  status,
  progressMessage,
  onCancel,
}) => {
  const statusWord = status === "queued" ? "Queued" : "Running";
  const pct = estimateProgressPercent(status, progressMessage);

  return (
    <section data-testid="progress-panel" className="space-y-4">
      <div className="card-surface p-6">
        <div className="flex items-center justify-between gap-4">
          <div className="flex min-w-0 items-center gap-2.5 text-sm">
            <span className="inline-flex items-center rounded-md border border-[var(--border)] bg-[var(--surface-subtle)] px-2 py-0.5 text-xs font-semibold text-[var(--fg)]">
              {statusWord}
            </span>
            <span className="truncate font-semibold text-[var(--fg)]">{fileName}</span>
            <span
              data-testid="live-progress-message"
              className="hidden truncate text-xs text-[var(--fg-muted)] sm:inline"
            >
              {progressMessage}
            </span>
          </div>

          <button
            type="button"
            onClick={onCancel}
            data-testid="cancel-job-button"
            className="interactive-control inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-[var(--border)] px-3 py-1.5 text-xs font-semibold text-[var(--fg)] hover:border-[var(--border-strong)] hover:bg-[var(--surface-subtle)]"
          >
            <RotateCcw size={16} strokeWidth={1.5} />
            <span>Reset</span>
          </button>
        </div>

        <div className="mt-4 h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-subtle)]">
          <div
            className="h-full rounded-full bg-[var(--accent)] transition-all duration-300 ease-out"
            style={{ width: `${pct}%` }}
          />
        </div>
      </div>

      {/* Skeleton Shimmer */}
      <div className="grid gap-4 sm:grid-cols-2" aria-hidden="true">
        <div className="card-surface space-y-3 p-6">
          <div className="skeleton-shimmer h-3 w-24 rounded" />
          <div className="skeleton-shimmer h-6 w-40 rounded" />
        </div>
        <div className="card-surface space-y-3 p-6">
          <div className="skeleton-shimmer h-3 w-20 rounded" />
          <div className="skeleton-shimmer h-7 w-28 rounded" />
        </div>
      </div>
      <div className="card-surface space-y-3 p-6" aria-hidden="true">
        <div className="skeleton-shimmer h-3 w-28 rounded" />
        <div className="skeleton-shimmer h-32 w-full rounded-lg" />
      </div>
    </section>
  );
};
