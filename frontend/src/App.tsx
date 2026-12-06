import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, Moon, RotateCcw, Sun } from "lucide-react";
import {
  ApiError,
  cancelJob,
  createAnalysisJob,
  fetchJobSchema,
  pollJobStatus,
} from "./api/client";
import { PredictSection } from "./components/PredictSection";
import { ProgressPanel } from "./components/ProgressPanel";
import { ResultDashboard } from "./components/ResultDashboard";
import { UploadPanel } from "./components/UploadPanel";
import type { AutoMLResult, F1Average, JobStatus, ModelSchema } from "./types/automl";

function readInitialTheme(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const saved = window.localStorage?.getItem("automl-theme");
    if (saved === "dark") return true;
    if (saved === "light") return false;
  } catch {
    // Ignore storage access errors
  }
  return (
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-color-scheme: dark)").matches
  );
}

function readInitialJobFromUrl(): string | null {
  if (typeof window === "undefined") return null;
  const params = new URLSearchParams(window.location.search);
  const job = params.get("job");
  return job && job.trim() ? job.trim() : null;
}

function syncJobToUrl(jobId: string | null): void {
  if (typeof window === "undefined") return;
  const url = new URL(window.location.href);
  if (jobId) {
    url.searchParams.set("job", jobId);
  } else {
    url.searchParams.delete("job");
  }
  window.history.replaceState({}, "", url.toString());
}

export const App: React.FC = () => {
  const [darkMode, setDarkMode] = useState<boolean>(readInitialTheme);
  const [jobId, setJobId] = useState<string | null>(readInitialJobFromUrl);
  const [fileName, setFileName] = useState<string>("dataset.csv");
  const [f1Average, setF1Average] = useState<F1Average>("weighted");
  const [jobStatus, setJobStatus] = useState<JobStatus | null>(() =>
    readInitialJobFromUrl() ? "running" : null
  );
  const [progressMessage, setProgressMessage] = useState<string>("");
  const [result, setResult] = useState<AutoMLResult | null>(null);
  const [schema, setSchema] = useState<ModelSchema | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isExpired, setIsExpired] = useState<boolean>(false);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);

  const pollTimerRef = useRef<number | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    try {
      window.localStorage?.setItem("automl-theme", darkMode ? "dark" : "light");
    } catch {
      // Ignore storage access errors
    }
  }, [darkMode]);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  useEffect(() => {
    syncJobToUrl(jobId);
  }, [jobId]);

  useEffect(() => {
    if (!jobId || jobStatus === "done" || jobStatus === "failed") {
      stopPolling();
      return;
    }

    let cancelled = false;

    const checkOnce = async () => {
      try {
        const state = await pollJobStatus(jobId);
        if (cancelled) return;
        setJobStatus(state.status);
        setProgressMessage(state.progress);

        if (state.status === "done" && state.result) {
          setResult(state.result);
          if (state.result.schema) {
            setSchema(state.result.schema);
          } else if (state.result.predict_available) {
            try {
              const fetchedSchema = await fetchJobSchema(jobId);
              if (!cancelled) setSchema(fetchedSchema);
            } catch {
              // Ignore optional schema fallback failure
            }
          }
          stopPolling();
        } else if (state.status === "failed") {
          setError(state.error || "Failed");
          setJobId(null);
          setJobStatus(null);
          stopPolling();
        }
      } catch (err) {
        if (cancelled) return;
        stopPolling();
        if (err instanceof ApiError && (err.code === "JOB_EXPIRED" || err.status === 404)) {
          setIsExpired(true);
          setJobStatus(null);
          return;
        }
        setError(err instanceof Error ? err.message : "Request failed");
        setJobId(null);
        setJobStatus(null);
      }
    };

    void checkOnce();
    pollTimerRef.current = window.setInterval(() => {
      void checkOnce();
    }, 2000);

    return () => {
      cancelled = true;
      stopPolling();
    };
  }, [jobId, jobStatus]);

  const handleStartJob = async (
    file: File,
    targetColumn: string,
    chosenF1: F1Average
  ) => {
    setError(null);
    setResult(null);
    setSchema(null);
    setIsExpired(false);
    setIsSubmitting(true);
    setFileName(file.name);
    setF1Average(chosenF1);

    try {
      const createdJobId = await createAnalysisJob(file, targetColumn, chosenF1);
      setJobId(createdJobId);
      setJobStatus("queued");
      setProgressMessage("Queued");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleCancelOrReset = () => {
    stopPolling();
    if (jobId && (jobStatus === "queued" || jobStatus === "running")) {
      void cancelJob(jobId);
    }
    setJobId(null);
    setJobStatus(null);
    setProgressMessage("");
    setResult(null);
    setSchema(null);
    setIsExpired(false);
    setError(null);
  };

  const isCenteredState = isExpired || (!jobId && !result);

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg)] text-[var(--fg)]">
      <header className="border-b border-[var(--border)] bg-[var(--surface)]">
        <div className="mx-auto flex max-w-[880px] items-center justify-between px-4 py-3">
          <span className="text-sm font-semibold tracking-tight text-[var(--fg)]">AutoML</span>
          <button
            type="button"
            onClick={() => setDarkMode(!darkMode)}
            data-testid="dark-mode-toggle"
            aria-label="Theme"
            className="interactive-control inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
          >
            {darkMode ? <Sun size={16} strokeWidth={1.5} /> : <Moon size={16} strokeWidth={1.5} />}
          </button>
        </div>
      </header>

      <main
        className={`mx-auto w-full max-w-[880px] flex-1 px-4 py-8 ${
          isCenteredState ? "flex flex-col" : "space-y-6"
        }`}
      >
        {isExpired && (
          <div className="mx-auto my-auto w-full max-w-[680px]">
            <div data-testid="job-expired-card" className="card-surface flex items-center justify-between p-6">
              <div className="flex items-center gap-2 text-sm font-semibold text-[var(--fg)]">
                <AlertCircle size={16} strokeWidth={1.5} className="text-[var(--fg-muted)]" />
                <span>Expired</span>
              </div>
              <button
                type="button"
                onClick={handleCancelOrReset}
                className="interactive-control inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 py-1.5 text-xs font-semibold text-[var(--accent-fg)] hover:bg-[var(--accent-hover)]"
              >
                <RotateCcw size={16} strokeWidth={1.5} />
                <span>Reset</span>
              </button>
            </div>
          </div>
        )}

        {!isExpired && !jobId && !result && (
          <div className="mx-auto my-auto w-full max-w-[680px]">
            <UploadPanel
              onSubmit={handleStartJob}
              externalError={error}
              onClearExternalError={() => setError(null)}
              isSubmitting={isSubmitting}
            />
          </div>
        )}

        {!isExpired && jobId && (jobStatus === "queued" || jobStatus === "running") && !result && (
          <ProgressPanel
            fileName={fileName}
            status={jobStatus}
            progressMessage={progressMessage}
            onCancel={handleCancelOrReset}
          />
        )}

        {!isExpired && result && (
          <>
            <ResultDashboard
              result={result}
              f1Average={f1Average}
              onReset={handleCancelOrReset}
            />
            {jobId && schema && (
              <PredictSection
                jobId={jobId}
                schema={schema}
                onReset={handleCancelOrReset}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
};

export default App;
