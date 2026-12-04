import React, { useEffect, useRef, useState } from "react";
import { Cpu, Moon, Sun } from "lucide-react";
import { cancelJob, createAnalysisJob, pollJobStatus } from "./api/client";
import { ProgressPanel } from "./components/ProgressPanel";
import { ResultDashboard } from "./components/ResultDashboard";
import { UploadPanel } from "./components/UploadPanel";
import type { AutoMLResult, F1Average, JobStatus } from "./types/automl";

export const App: React.FC = () => {
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    if (typeof window !== "undefined") {
      return window.localStorage.getItem("automl-theme") === "dark";
    }
    return false;
  });

  const [jobId, setJobId] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>("");
  const [f1Average, setF1Average] = useState<F1Average>("weighted");
  const [jobStatus, setJobStatus] = useState<JobStatus | null>(null);
  const [progressMessage, setProgressMessage] = useState<string>("");
  const [result, setResult] = useState<AutoMLResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);

  const pollTimerRef = useRef<number | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
      window.localStorage.setItem("automl-theme", "dark");
    } else {
      root.classList.remove("dark");
      window.localStorage.setItem("automl-theme", "light");
    }
  }, [darkMode]);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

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
          stopPolling();
        } else if (state.status === "failed") {
          setError(state.error || "Model training job failed.");
          setJobId(null);
          setJobStatus(null);
          stopPolling();
        }
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to poll job status.");
        setJobId(null);
        setJobStatus(null);
        stopPolling();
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
    setIsSubmitting(true);
    setFileName(file.name);
    setF1Average(chosenF1);

    try {
      const createdJobId = await createAnalysisJob(file, targetColumn, chosenF1);
      setJobId(createdJobId);
      setJobStatus("queued");
      setProgressMessage("Job submitted. Waiting for background ML worker...");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload CSV.");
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
    setError(null);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors dark:bg-slate-950 dark:text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/85 backdrop-blur dark:border-slate-800/80 dark:bg-slate-900/85">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-extrabold tracking-tight text-slate-900 sm:text-lg dark:text-white">
                AutoML CSV Analyzer
              </h1>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Automated Problem Detection • Leak-Free Preprocessing • Multi-Model Leaderboard
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setDarkMode(!darkMode)}
            data-testid="dark-mode-toggle"
            aria-label="Toggle dark mode"
            className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-100 px-3 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-200 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            {darkMode ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4 text-indigo-600" />}
            <span className="hidden sm:inline">{darkMode ? "Light" : "Dark"} Mode</span>
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        {!jobId && !result && (
          <div className="mx-auto max-w-4xl">
            <div className="mb-7 text-center">
              <h2 className="text-2xl font-extrabold tracking-tight text-slate-900 sm:text-3xl dark:text-white">
                Upload a CSV &amp; Find the Best ML Model Automatically
              </h2>
              <p className="mx-auto mt-2 max-w-2xl text-sm text-slate-600 dark:text-slate-400">
                All preprocessing, train/test splitting, cross-validation, and hyperparameter tuning execute securely on the Python FastAPI backend.
              </p>
            </div>

            <UploadPanel
              onSubmit={handleStartJob}
              externalError={error}
              onClearExternalError={() => setError(null)}
              isSubmitting={isSubmitting}
            />
          </div>
        )}

        {jobId && (jobStatus === "queued" || jobStatus === "running") && !result && (
          <ProgressPanel
            jobId={jobId}
            fileName={fileName}
            status={jobStatus}
            progressMessage={progressMessage}
            onCancel={handleCancelOrReset}
          />
        )}

        {result && (
          <ResultDashboard
            result={result}
            fileName={fileName}
            f1Average={f1Average}
            onReset={handleCancelOrReset}
          />
        )}
      </main>
    </div>
  );
};

export default App;
