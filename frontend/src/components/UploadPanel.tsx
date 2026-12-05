import React, { useRef, useState } from "react";
import { AlertCircle, RotateCcw, Upload } from "lucide-react";
import type { CsvPreviewData, F1Average } from "../types/automl";
import { extractCsvPreview, formatBytes } from "../utils/csvPreview";

const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;

interface UploadPanelProps {
  onSubmit: (file: File, targetColumn: string, f1Average: F1Average) => void;
  externalError: string | null;
  onClearExternalError: () => void;
  isSubmitting: boolean;
}

export const UploadPanel: React.FC<UploadPanelProps> = ({
  onSubmit,
  externalError,
  onClearExternalError,
  isSubmitting,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<CsvPreviewData | null>(null);
  const [targetColumn, setTargetColumn] = useState<string>("");
  const [localError, setLocalError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const activeError = localError || externalError;

  const handleReset = () => {
    setSelectedFile(null);
    setPreview(null);
    setTargetColumn("");
    setLocalError(null);
    onClearExternalError();
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const processPickedFile = async (file: File) => {
    setLocalError(null);
    onClearExternalError();
    setTargetColumn("");

    if (!file.name.toLowerCase().endsWith(".csv")) {
      setSelectedFile(file);
      setPreview(null);
      setLocalError("Invalid CSV");
      return;
    }

    if (file.size === 0) {
      setSelectedFile(file);
      setPreview(null);
      setLocalError("Empty CSV");
      return;
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setSelectedFile(file);
      setPreview(null);
      setLocalError("File too large");
      return;
    }

    try {
      const parsed = await extractCsvPreview(file, 5);
      setSelectedFile(file);
      setPreview(parsed);

      if (parsed.headers.length < 2) {
        setLocalError("Too few columns");
        return;
      }

      if (!parsed.isTruncatedCount && parsed.approxRowCount < 30) {
        setLocalError("Too few rows");
        return;
      }
    } catch {
      setSelectedFile(file);
      setPreview(null);
      setLocalError("Invalid CSV");
    }
  };

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      void processPickedFile(file);
    }
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void processPickedFile(file);
    }
  };

  const canStart = Boolean(selectedFile && preview && !localError && !isSubmitting);

  return (
    <section className="space-y-4">
      <div className="card-surface p-6">
        <div className="mb-4 flex items-center justify-between">
          <h1 className="text-sm font-semibold text-[var(--fg)]">Upload CSV</h1>
          {selectedFile && (
            <button
              type="button"
              onClick={handleReset}
              data-testid="upload-reset-button"
              className="interactive-control inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] px-2.5 py-1 text-xs font-semibold text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
            >
              <RotateCcw size={16} strokeWidth={1.5} />
              <span>Reset</span>
            </button>
          )}
        </div>

        <div
          role="button"
          tabIndex={0}
          aria-label="Drop CSV or browse"
          data-testid="upload-dropzone"
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`interactive-control flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-4 py-10 text-center ${
            isDragging
              ? "border-[var(--accent)] bg-[var(--accent-subtle)]"
              : "border-[var(--border-strong)] bg-[var(--surface-subtle)] hover:border-[var(--fg-muted)]"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            data-testid="csv-file-input"
            onChange={handleFileChange}
            className="hidden"
          />
          <Upload size={16} strokeWidth={1.5} className="text-[var(--fg-muted)]" />
          <p className="mt-2 text-sm font-semibold text-[var(--fg)]">Drop CSV or browse</p>

          {selectedFile && (
            <div className="mt-3 inline-flex items-center gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] px-3 py-1 text-xs text-[var(--fg)]">
              <span data-testid="selected-file-name" className="font-semibold">
                {selectedFile.name}
              </span>
              <span className="tabular-nums text-[var(--fg-muted)]">
                {formatBytes(selectedFile.size)}
              </span>
            </div>
          )}
        </div>

        {activeError && (
          <div
            role="alert"
            data-testid="error-banner"
            className="mt-4 flex items-center justify-between gap-3 rounded-lg border border-[var(--border)] bg-[var(--danger-subtle)] px-3 py-2 text-xs text-[var(--danger)]"
          >
            <div className="flex items-center gap-2">
              <AlertCircle size={16} strokeWidth={1.5} className="shrink-0" />
              <span className="font-semibold">{activeError}</span>
            </div>
            <button
              type="button"
              onClick={handleReset}
              className="interactive-control rounded px-2 py-0.5 font-semibold hover:underline"
            >
              Reset
            </button>
          </div>
        )}
      </div>

      {selectedFile && preview && preview.headers.length >= 2 && !localError && (
        <div className="card-surface animate-fade-rise space-y-4 p-6">
          <div className="overflow-x-auto rounded-lg border border-[var(--border)]">
            <table className="min-w-full divide-y divide-[var(--border)] text-left text-xs">
              <thead className="bg-[var(--surface-subtle)]">
                <tr>
                  {preview.headers.map((header) => (
                    <th
                      key={header}
                      className={`whitespace-nowrap px-3 py-2 font-semibold ${
                        targetColumn === header ? "text-[var(--accent)]" : "text-[var(--fg)]"
                      }`}
                    >
                      {header}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]">
                {preview.rows.map((row, rIdx) => (
                  <tr key={rIdx}>
                    {row.map((cell, cIdx) => (
                      <td
                        key={cIdx}
                        className="tabular-nums max-w-[160px] truncate whitespace-nowrap px-3 py-2 text-[var(--fg-muted)]"
                      >
                        {cell || "—"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
            <div className="w-full sm:max-w-xs">
              <label
                htmlFor="target-column-select"
                className="mb-1.5 block text-xs font-semibold text-[var(--fg)]"
              >
                Target
              </label>
              <select
                id="target-column-select"
                value={targetColumn}
                onChange={(e) => setTargetColumn(e.target.value)}
                className="interactive-control w-full rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-sm text-[var(--fg)] hover:border-[var(--border-strong)]"
              >
                <option value="">Auto</option>
                {preview.headers.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="button"
              disabled={!canStart}
              data-testid="start-analysis-button"
              onClick={() => {
                if (selectedFile) {
                  onSubmit(selectedFile, targetColumn, "weighted");
                }
              }}
              className="interactive-control inline-flex items-center justify-center rounded-lg bg-[var(--accent)] px-4 py-2 text-sm font-semibold text-[var(--accent-fg)] hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Analyze
            </button>
          </div>
        </div>
      )}
    </section>
  );
};
