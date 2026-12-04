import React, { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileSpreadsheet,
  Play,
  SlidersHorizontal,
  Table2,
  Trash2,
  UploadCloud,
} from "lucide-react";
import type { CsvPreviewData, F1Average } from "../types/automl";
import { extractCsvPreview, formatBytes } from "../utils/csvPreview";

const MAX_UPLOAD_BYTES = 20 * 1024 * 1024; // 20 MB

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
  const [f1Average, setF1Average] = useState<F1Average>("weighted");
  const [localError, setLocalError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const activeError = localError || externalError;

  const handleResetFile = () => {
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
      setLocalError(
        `Unsupported file format "${file.name.split(".").pop() || "unknown"}". Please upload a valid .csv file.`
      );
      return;
    }

    if (file.size === 0) {
      setSelectedFile(file);
      setPreview(null);
      setLocalError("The selected CSV file is empty (0 bytes). Please choose a CSV with at least 30 rows and 2 columns.");
      return;
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setSelectedFile(file);
      setPreview(null);
      setLocalError(
        `File size (${formatBytes(file.size)}) exceeds the maximum upload limit of 20 MB.`
      );
      return;
    }

    try {
      const parsed = await extractCsvPreview(file, 5);
      setSelectedFile(file);
      setPreview(parsed);

      if (parsed.headers.length < 2) {
        setLocalError(
          `Dataset must contain at least 2 columns, but "${file.name}" has ${parsed.headers.length} column(s).`
        );
        return;
      }

      if (!parsed.isTruncatedCount && parsed.approxRowCount < 30) {
        setLocalError(
          `Dataset must contain at least 30 data rows, but "${file.name}" has only ${parsed.approxRowCount} row(s).`
        );
        return;
      }
    } catch {
      setSelectedFile(file);
      setPreview(null);
      setLocalError("Could not read CSV preview. Please verify the file is a valid UTF-8 CSV.");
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
    <div className="space-y-6">
      {/* Error Banner */}
      {activeError && (
        <div
          role="alert"
          data-testid="error-banner"
          className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-rose-900 shadow-sm dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600 dark:text-rose-400" />
            <div className="flex-1">
              <h3 className="text-sm font-semibold">Unable to process dataset</h3>
              <p className="mt-1 text-sm leading-relaxed opacity-90">{activeError}</p>
            </div>
            <button
              type="button"
              onClick={handleResetFile}
              className="rounded-lg px-2.5 py-1 text-xs font-medium text-rose-700 hover:bg-rose-100 dark:text-rose-300 dark:hover:bg-rose-900/50"
            >
              Reset
            </button>
          </div>
        </div>
      )}

      {/* Drag & Drop Upload Box */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        data-testid="upload-dropzone"
        className={`group relative cursor-pointer rounded-2xl border-2 border-dashed p-8 sm:p-10 text-center transition-all ${
          isDragging
            ? "border-indigo-500 bg-indigo-50/70 dark:border-indigo-400 dark:bg-indigo-950/30"
            : selectedFile && !localError
              ? "border-emerald-400/80 bg-emerald-50/30 dark:border-emerald-700/70 dark:bg-emerald-950/15"
              : "border-slate-300 bg-white hover:border-indigo-400 hover:bg-slate-50/80 dark:border-slate-700 dark:bg-slate-900 dark:hover:border-indigo-500/70 dark:hover:bg-slate-900/80"
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          data-testid="csv-file-input"
          onChange={handleFileChange}
          className="hidden"
        />

        <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-100 text-indigo-600 transition-transform group-hover:scale-105 dark:bg-indigo-950/80 dark:text-indigo-400">
          <UploadCloud className="h-7 w-7" />
        </div>

        <h2 className="mt-4 text-lg font-semibold text-slate-900 dark:text-white">
          {selectedFile ? "Replace CSV dataset" : "Drop your CSV file here, or click to browse"}
        </h2>
        <p className="mt-1.5 text-sm text-slate-500 dark:text-slate-400">
          Accepts <span className="font-medium text-slate-700 dark:text-slate-300">.csv</span> up to{" "}
          <span className="font-medium text-slate-700 dark:text-slate-300">20 MB</span> (minimum 30 rows &amp; 2 columns)
        </p>

        {selectedFile && (
          <div
            onClick={(e) => e.stopPropagation()}
            className="mt-5 inline-flex flex-wrap items-center justify-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-left shadow-sm dark:border-slate-700 dark:bg-slate-800"
          >
            <FileSpreadsheet className="h-5 w-5 text-indigo-600 dark:text-indigo-400" />
            <div>
              <p className="text-sm font-semibold text-slate-800 dark:text-slate-100" data-testid="selected-file-name">
                {selectedFile.name}
              </p>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {formatBytes(selectedFile.size)}
                {preview && preview.headers.length > 0 && ` • ${preview.headers.length} columns`}
                {preview && preview.approxRowCount > 0 &&
                  ` • ${preview.isTruncatedCount ? `${preview.approxRowCount}+` : preview.approxRowCount} rows`}
              </p>
            </div>
            {!localError && (
              <CheckCircle2 className="h-4 w-4 text-emerald-500" aria-label="Valid CSV" />
            )}
            <button
              type="button"
              onClick={handleResetFile}
              title="Remove file"
              className="ml-1 rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-rose-600 dark:hover:bg-slate-700 dark:hover:text-rose-400"
            >
              <Trash2 className="h-4 w-4" />
            </button>
          </div>
        )}
      </div>

      {/* Preview + Configuration Card */}
      {selectedFile && preview && preview.headers.length >= 2 && !localError && (
        <div className="space-y-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          {/* Options Row */}
          <div className="grid gap-5 md:grid-cols-2">
            <div>
              <label
                htmlFor="target-column-select"
                className="flex items-center gap-2 text-sm font-semibold text-slate-800 dark:text-slate-200"
              >
                <SlidersHorizontal className="h-4 w-4 text-indigo-500" />
                Target Column (Optional)
              </label>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Leave on Auto-detect to match common target names or use the last column.
              </p>
              <select
                id="target-column-select"
                value={targetColumn}
                onChange={(e) => setTargetColumn(e.target.value)}
                className="mt-2 w-full rounded-xl border border-slate-300 bg-slate-50 px-3.5 py-2.5 text-sm font-medium text-slate-800 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              >
                <option value="">✨ Auto-detect target column (Default)</option>
                {preview.headers.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="f1-average-select"
                className="flex items-center gap-2 text-sm font-semibold text-slate-800 dark:text-slate-200"
              >
                <SlidersHorizontal className="h-4 w-4 text-indigo-500" />
                Classification Ranking Metric
              </label>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Used when the dataset is detected as classification (regression always ranks by R²).
              </p>
              <select
                id="f1-average-select"
                value={f1Average}
                onChange={(e) => setF1Average(e.target.value as F1Average)}
                className="mt-2 w-full rounded-xl border border-slate-300 bg-slate-50 px-3.5 py-2.5 text-sm font-medium text-slate-800 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              >
                <option value="weighted">Weighted F1 Score (Default)</option>
                <option value="macro">Macro F1 Score</option>
              </select>
            </div>
          </div>

          {/* 5-Row Data Preview */}
          <div>
            <div className="mb-2.5 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-800 dark:text-slate-200">
                <Table2 className="h-4 w-4 text-indigo-500" />
                Data Preview (First {preview.rows.length} rows)
              </div>
              <span className="text-xs text-slate-500 dark:text-slate-400">
                {preview.headers.length} columns detected
              </span>
            </div>

            <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs dark:divide-slate-800">
                <thead className="bg-slate-50 dark:bg-slate-800/70">
                  <tr>
                    {preview.headers.map((header) => {
                      const isPicked = targetColumn === header;
                      return (
                        <th
                          key={header}
                          className={`whitespace-nowrap px-3.5 py-2.5 font-semibold ${
                            isPicked
                              ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                              : "text-slate-700 dark:text-slate-300"
                          }`}
                        >
                          {header}
                          {isPicked && (
                            <span className="ml-1.5 rounded bg-indigo-600 px-1.5 py-0.5 text-[10px] font-bold text-white">
                              TARGET
                            </span>
                          )}
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white dark:divide-slate-800/60 dark:bg-slate-900">
                  {preview.rows.map((row, rIdx) => (
                    <tr key={rIdx} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                      {row.map((cell, cIdx) => (
                        <td
                          key={cIdx}
                          className="max-w-[180px] truncate whitespace-nowrap px-3.5 py-2 text-slate-600 dark:text-slate-300"
                          title={cell}
                        >
                          {cell !== "" ? cell : <span className="italic text-slate-400">null</span>}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Submit Action */}
          <div className="flex items-center justify-end gap-3 pt-2">
            <button
              type="button"
              onClick={handleResetFile}
              className="rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              Clear
            </button>
            <button
              type="button"
              disabled={!canStart}
              data-testid="start-analysis-button"
              onClick={() => {
                if (selectedFile) {
                  onSubmit(selectedFile, targetColumn, f1Average);
                }
              }}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-6 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Play className="h-4 w-4 fill-current" />
              {isSubmitting ? "Uploading CSV..." : "Run AutoML Analysis"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
