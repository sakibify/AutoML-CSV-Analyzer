import type { F1Average, JobStatusResponse, ModelSchema, PredictResponse } from "../types/automl";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export class ApiError extends Error {
  status: number;
  code?: string;
  fieldErrors?: Record<string, string>;

  constructor(
    message: string,
    status: number,
    options?: { code?: string; fieldErrors?: Record<string, string> }
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = options?.code;
    this.fieldErrors = options?.fieldErrors;
  }
}

function mapShortUploadError(status: number, rawMessage: string): string {
  const lower = rawMessage.toLowerCase();
  if (status === 413 || lower.includes("exceeds")) return "File too large";
  if (lower.includes("empty")) return "Empty CSV";
  if (lower.includes(".csv") || lower.includes("unsupported file")) return "Invalid CSV";
  if (lower.includes("at least 2 columns")) return "Too few columns";
  if (lower.includes("at least 30 rows")) return "Too few rows";
  if (lower.includes("parse") || lower.includes("binary") || lower.includes("decode")) return "Invalid CSV";
  if (status === 429) return "Too many requests";
  return rawMessage.split(/\s+/).length <= 7 ? rawMessage : "Request failed";
}

async function parseErrorResponse(response: Response): Promise<ApiError> {
  let code: string | undefined;
  let fieldErrors: Record<string, string> | undefined;
  let rawMessage = "Request failed";

  try {
    const payload = (await response.json()) as {
      code?: string;
      detail?: string;
      error?: string;
      errors?: Record<string, string>;
    };
    if (typeof payload.code === "string") {
      code = payload.code;
    }
    if (payload.errors && typeof payload.errors === "object") {
      fieldErrors = payload.errors;
    }
    if (typeof payload.detail === "string" && payload.detail.trim()) {
      rawMessage = payload.detail.trim();
    } else if (typeof payload.error === "string" && payload.error.trim()) {
      rawMessage = payload.error.trim();
    }
  } catch {
    // Keep concise fallback message
  }

  if (code === "JOB_EXPIRED") {
    return new ApiError("Expired", response.status, { code, fieldErrors });
  }
  if (code === "RATE_LIMITED" || response.status === 429) {
    return new ApiError("Too many requests", response.status, { code: code || "RATE_LIMITED" });
  }

  const shortMsg = mapShortUploadError(response.status, rawMessage);
  return new ApiError(shortMsg, response.status, { code, fieldErrors });
}

export async function createAnalysisJob(
  file: File,
  targetColumn: string,
  f1Average: F1Average
): Promise<string> {
  const formData = new FormData();
  formData.append("file", file);
  if (targetColumn.trim()) {
    formData.append("target_column", targetColumn.trim());
  }
  formData.append("f1_average", f1Average);

  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/jobs`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new ApiError("Server unreachable", 0);
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  const data = (await response.json()) as { job_id: string };
  return data.job_id;
}

export async function pollJobStatus(jobId: string): Promise<JobStatusResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`);
  } catch {
    throw new ApiError("Server unreachable", 0);
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  return (await response.json()) as JobStatusResponse;
}

export async function fetchJobSchema(jobId: string): Promise<ModelSchema> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/schema`);
  } catch {
    throw new ApiError("Server unreachable", 0);
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  return (await response.json()) as ModelSchema;
}

export async function submitPrediction(
  jobId: string,
  values: Record<string, string | number | boolean | null>
): Promise<PredictResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ values }),
    });
  } catch {
    throw new ApiError("Server unreachable", 0);
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  return (await response.json()) as PredictResponse;
}

export async function cancelJob(jobId: string): Promise<void> {
  try {
    await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`, {
      method: "DELETE",
    });
  } catch {
    // Ignore best-effort cancel errors
  }
}
