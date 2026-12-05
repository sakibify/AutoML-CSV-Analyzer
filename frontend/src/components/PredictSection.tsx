import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { Controller, useForm } from "react-hook-form";
import { AlertCircle, Check, ChevronDown, Loader2, RotateCcw } from "lucide-react";
import { ApiError, submitPrediction } from "../api/client";
import type { CategoricalSchemaFeature, ModelSchema, PredictResponse } from "../types/automl";

interface PredictSectionProps {
  jobId: string;
  schema: ModelSchema;
  onReset: () => void;
  onPredictFn?: (
    jobId: string,
    values: Record<string, string | number | boolean | null>
  ) => Promise<PredictResponse>;
}

interface SearchableSelectProps {
  id: string;
  label: string;
  categories: string[];
  value: string;
  nullable: boolean;
  onChange: (val: string) => void;
  onBlur: () => void;
}

const SearchableSelect: React.FC<SearchableSelectProps> = ({
  id,
  categories,
  value,
  nullable,
  onChange,
  onBlur,
}) => {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const containerRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
        onBlur();
      }
    };
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, [onBlur]);

  useEffect(() => {
    if (open) {
      searchInputRef.current?.focus();
    }
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return categories;
    return categories.filter((c) => c.toLowerCase().includes(q));
  }, [categories, query]);

  return (
    <div ref={containerRef} className="relative">
      <button
        id={id}
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
        className="interactive-control flex w-full items-center justify-between rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-left text-sm text-[var(--fg)] hover:border-[var(--border-strong)]"
      >
        <span className={value ? "truncate text-[var(--fg)]" : "truncate text-[var(--fg-muted)]"}>
          {value || (nullable ? "Auto" : "")}
        </span>
        <ChevronDown size={16} strokeWidth={1.5} className="shrink-0 text-[var(--fg-muted)]" />
      </button>

      {open && (
        <div className="card-surface absolute z-20 mt-1 w-full p-1.5 shadow-sm">
          <input
            ref={searchInputRef}
            type="text"
            value={query}
            aria-label={id}
            onChange={(e) => setQuery(e.target.value)}
            className="mb-1 w-full rounded-md border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 py-1.5 text-xs text-[var(--fg)]"
          />
          <ul
            role="listbox"
            className="max-h-44 overflow-y-auto text-xs"
          >
            {nullable && (
              <li>
                <button
                  type="button"
                  role="option"
                  aria-selected={value === ""}
                  onClick={() => {
                    onChange("");
                    setOpen(false);
                    setQuery("");
                    onBlur();
                  }}
                  className="flex w-full items-center justify-between rounded px-2.5 py-1.5 text-left text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)]"
                >
                  <span>Auto</span>
                  {value === "" && <Check size={16} strokeWidth={1.5} />}
                </button>
              </li>
            )}
            {filtered.map((opt) => (
              <li key={opt}>
                <button
                  type="button"
                  role="option"
                  aria-selected={value === opt}
                  onClick={() => {
                    onChange(opt);
                    setOpen(false);
                    setQuery("");
                    onBlur();
                  }}
                  className="flex w-full items-center justify-between rounded px-2.5 py-1.5 text-left text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                >
                  <span className="truncate">{opt}</span>
                  {value === opt && <Check size={16} strokeWidth={1.5} className="text-[var(--accent)]" />}
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};

export const PredictSection: React.FC<PredictSectionProps> = ({
  jobId,
  schema,
  onReset,
  onPredictFn = submitPrediction,
}) => {
  const baseId = useId();
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [isExpired, setIsExpired] = useState<boolean>(false);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);

  const defaultValues = useMemo(() => {
    const vals: Record<string, string> = {};
    for (const feat of schema.features) {
      vals[feat.name] = "";
    }
    return vals;
  }, [schema]);

  const {
    register,
    control,
    handleSubmit,
    reset,
    setError,
    formState: { errors },
  } = useForm<Record<string, string>>({
    defaultValues,
    mode: "onBlur",
    reValidateMode: "onChange",
  });

  useEffect(() => {
    reset(defaultValues);
    setPrediction(null);
    setFormError(null);
    setIsExpired(false);
  }, [defaultValues, reset]);

  const handleClear = () => {
    reset(defaultValues);
    setFormError(null);
  };

  const onValidSubmit = async (rawFormValues: Record<string, string>) => {
    setFormError(null);
    setIsPredicting(true);

    const payloadValues: Record<string, string | number | boolean | null> = {};
    for (const feat of schema.features) {
      const raw = (rawFormValues[feat.name] ?? "").trim();
      if (raw === "") {
        payloadValues[feat.name] = null;
      } else if (feat.type === "numeric") {
        payloadValues[feat.name] = Number(raw);
      } else {
        payloadValues[feat.name] = raw;
      }
    }

    try {
      const res = await onPredictFn(jobId, payloadValues);
      setPrediction(res);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.code === "JOB_EXPIRED" || err.status === 404) {
          setIsExpired(true);
          return;
        }
        if (err.fieldErrors) {
          for (const [fieldName, msg] of Object.entries(err.fieldErrors)) {
            if (fieldName === "values") {
              setFormError(msg);
            } else {
              setError(fieldName, { type: "server", message: msg });
            }
          }
          return;
        }
        setFormError(err.message);
      } else {
        setFormError("Request failed");
      }
    } finally {
      setIsPredicting(false);
    }
  };

  if (isExpired) {
    return (
      <section data-testid="predict-expired" className="card-surface p-6">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--fg)]">
            <AlertCircle size={16} strokeWidth={1.5} className="text-[var(--fg-muted)]" />
            <span>Expired</span>
          </div>
          <button
            type="button"
            onClick={onReset}
            className="interactive-control inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 py-1.5 text-xs font-semibold text-[var(--accent-fg)] hover:bg-[var(--accent-hover)]"
          >
            <RotateCcw size={16} strokeWidth={1.5} />
            <span>Reset</span>
          </button>
        </div>
      </section>
    );
  }

  return (
    <section data-testid="predict-section" className="card-surface space-y-6 p-6">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold text-[var(--fg)]">Predict</h2>
      </div>

      <form noValidate onSubmit={handleSubmit(onValidSubmit)} className="space-y-5">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          {schema.features.map((feat) => {
            const inputId = `${baseId}-${feat.name}`;
            const fieldError = errors[feat.name]?.message;

            if (feat.type === "numeric") {
              return (
                <div key={feat.name} className="space-y-1">
                  <label
                    htmlFor={inputId}
                    className="block text-xs font-semibold text-[var(--fg)]"
                  >
                    {feat.name}
                  </label>
                  <input
                    id={inputId}
                    type="number"
                    step={feat.step}
                    placeholder={String(feat.median)}
                    aria-invalid={Boolean(fieldError)}
                    {...register(feat.name, {
                      validate: (val) => {
                        const trimmed = (val ?? "").trim();
                        if (trimmed === "") {
                          return feat.nullable ? true : "Enter a number";
                        }
                        const num = Number(trimmed);
                        return Number.isFinite(num) ? true : "Enter a number";
                      },
                    })}
                    className={`tabular-nums interactive-control w-full rounded-lg border bg-[var(--surface)] px-3 py-2 text-sm text-[var(--fg)] placeholder:text-[var(--fg-muted)] ${
                      fieldError
                        ? "border-[var(--danger)]"
                        : "border-[var(--border)] hover:border-[var(--border-strong)]"
                    }`}
                  />
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="tabular-nums text-[var(--fg-muted)]">
                      {`${feat.min} – ${feat.max}`}
                    </span>
                    {fieldError && (
                      <span role="alert" className="font-semibold text-[var(--danger)]">
                        {fieldError}
                      </span>
                    )}
                  </div>
                </div>
              );
            }

            if (feat.type === "categorical") {
              const catFeat = feat as CategoricalSchemaFeature;
              const useSearchable = catFeat.categories.length > 12;

              return (
                <div key={feat.name} className="space-y-1">
                  <label
                    htmlFor={inputId}
                    className="block text-xs font-semibold text-[var(--fg)]"
                  >
                    {feat.name}
                  </label>

                  {useSearchable ? (
                    <Controller
                      name={feat.name}
                      control={control}
                      rules={{
                        validate: (val) => {
                          if ((val ?? "").trim() === "" && !catFeat.nullable) {
                            return "Select an option";
                          }
                          return true;
                        },
                      }}
                      render={({ field }) => (
                        <SearchableSelect
                          id={inputId}
                          label={feat.name}
                          categories={catFeat.categories}
                          value={field.value}
                          nullable={catFeat.nullable}
                          onChange={field.onChange}
                          onBlur={field.onBlur}
                        />
                      )}
                    />
                  ) : (
                    <select
                      id={inputId}
                      aria-invalid={Boolean(fieldError)}
                      {...register(feat.name, {
                        validate: (val) => {
                          if ((val ?? "").trim() === "" && !catFeat.nullable) {
                            return "Select an option";
                          }
                          return true;
                        },
                      })}
                      className={`interactive-control w-full rounded-lg border bg-[var(--surface)] px-3 py-2 text-sm text-[var(--fg)] ${
                        fieldError
                          ? "border-[var(--danger)]"
                          : "border-[var(--border)] hover:border-[var(--border-strong)]"
                      }`}
                    >
                      <option value="">{catFeat.nullable ? "Auto" : ""}</option>
                      {catFeat.categories.map((cat) => (
                        <option key={cat} value={cat}>
                          {cat}
                        </option>
                      ))}
                    </select>
                  )}

                  {fieldError && (
                    <p role="alert" className="text-[11px] font-semibold text-[var(--danger)]">
                      {fieldError}
                    </p>
                  )}
                </div>
              );
            }

            return (
              <div key={feat.name} className="space-y-1">
                <label
                  htmlFor={inputId}
                  className="block text-xs font-semibold text-[var(--fg)]"
                >
                  {feat.name}
                </label>
                <input
                  id={inputId}
                  type="text"
                  aria-invalid={Boolean(fieldError)}
                  {...register(feat.name, {
                    validate: (val) => {
                      if ((val ?? "").trim() === "" && !feat.nullable) {
                        return "Required";
                      }
                      return true;
                    },
                  })}
                  className={`interactive-control w-full rounded-lg border bg-[var(--surface)] px-3 py-2 text-sm text-[var(--fg)] ${
                    fieldError
                      ? "border-[var(--danger)]"
                      : "border-[var(--border)] hover:border-[var(--border-strong)]"
                  }`}
                />
                {fieldError && (
                  <p role="alert" className="text-[11px] font-semibold text-[var(--danger)]">
                    {fieldError}
                  </p>
                )}
              </div>
            );
          })}
        </div>

        {formError && (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-lg bg-[var(--danger-subtle)] px-3 py-2 text-xs font-semibold text-[var(--danger)]"
          >
            <AlertCircle size={16} strokeWidth={1.5} />
            <span>{formError}</span>
          </div>
        )}

        <div className="flex items-center gap-2">
          <button
            type="submit"
            disabled={isPredicting}
            data-testid="predict-submit-button"
            className="interactive-control inline-flex items-center gap-2 rounded-lg bg-[var(--accent)] px-4 py-2 text-sm font-semibold text-[var(--accent-fg)] hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isPredicting && <Loader2 size={16} strokeWidth={1.5} className="animate-spin" />}
            <span>Predict</span>
          </button>

          <button
            type="button"
            onClick={handleClear}
            data-testid="predict-clear-button"
            className="interactive-control rounded-lg border border-[var(--border)] px-4 py-2 text-sm font-semibold text-[var(--fg)] hover:border-[var(--border-strong)] hover:bg-[var(--surface-subtle)]"
          >
            Clear
          </button>
        </div>
      </form>

      {/* Output Panel */}
      <div aria-live="polite">
        {prediction && (
          <div
            data-testid="predict-output"
            className="animate-fade-rise rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-5"
          >
            {prediction.problem_type === "classification" ? (
              <div className="space-y-4">
                <div className="flex flex-wrap items-baseline justify-between gap-4">
                  <div>
                    <p className="text-xs font-semibold text-[var(--fg-muted)]">Prediction</p>
                    <p
                      data-testid="predict-value"
                      className="mt-1 text-2xl font-semibold tracking-tight text-[var(--fg)]"
                    >
                      {prediction.prediction}
                    </p>
                  </div>
                  <div className="text-right">
                    <p className="text-xs font-semibold text-[var(--fg-muted)]">Confidence</p>
                    <p
                      data-testid="predict-confidence"
                      className="tabular-nums mt-1 text-xl font-semibold tracking-tight text-[var(--fg)]"
                    >
                      {`${(prediction.confidence * 100).toFixed(1)}%`}
                    </p>
                  </div>
                </div>

                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--border)]">
                  <div
                    className="h-full rounded-full bg-[var(--accent)] transition-all duration-200 ease-out"
                    style={{ width: `${Math.min(100, Math.max(0, prediction.confidence * 100))}%` }}
                  />
                </div>

                <div className="space-y-2 border-t border-[var(--border)] pt-3">
                  {prediction.probabilities.slice(0, 6).map((item) => (
                    <div
                      key={item.label}
                      className="grid grid-cols-[minmax(80px,140px)_1fr_48px] items-center gap-3 text-xs"
                    >
                      <span className="truncate text-[var(--fg)]">{item.label}</span>
                      <div className="h-1.5 overflow-hidden rounded-full bg-[var(--border)]">
                        <div
                          className="h-full rounded-full bg-[var(--fg-muted)]"
                          style={{ width: `${Math.min(100, Math.max(0, item.p * 100))}%` }}
                        />
                      </div>
                      <span className="tabular-nums text-right text-[var(--fg-muted)]">
                        {`${(item.p * 100).toFixed(1)}%`}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div>
                <p className="text-xs font-semibold text-[var(--fg-muted)]">Value</p>
                <p
                  data-testid="predict-value"
                  className="tabular-nums mt-1 text-3xl font-semibold tracking-tight text-[var(--fg)]"
                >
                  {prediction.prediction.toFixed(4)}
                </p>
              </div>
            )}

            {prediction.warnings.length > 0 && (
              <div className="mt-3 space-y-1 border-t border-[var(--border)] pt-2">
                {prediction.warnings.map((w, idx) => (
                  <div key={idx} className="flex items-center gap-2 text-xs text-[var(--warn)]">
                    <AlertCircle size={16} strokeWidth={1.5} className="shrink-0" />
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
};
