import type { F1Average, JobStatusResponse } from "../types/automl";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ?? "";

async function extractErrorMessage(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { detail?: string; error?: string };
    if (typeof payload.detail === "string" && payload.detail.trim()) {
      return payload.detail;
    }
    if (typeof payload.error === "string" && payload.error.trim()) {
      return payload.error;
    }
  } catch {
    // Fallback to HTTP status text below
  }
  return `Server error (${response.status} ${response.statusText || "Request failed"})`;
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
    throw new Error("Could not reach the AutoML backend server. Please verify the API server is running.");
  }

  if (!response.ok) {
    throw new Error(await extractErrorMessage(response));
  }

  const data = (await response.json()) as { job_id: string };
  return data.job_id;
}

export async function pollJobStatus(jobId: string): Promise<JobStatusResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`);
  } catch {
    throw new Error("Lost connection to the backend server while checking job progress.");
  }

  if (!response.ok) {
    throw new Error(await extractErrorMessage(response));
  }

  return (await response.json()) as JobStatusResponse;
}

export async function cancelJob(jobId: string): Promise<void> {
  try {
    await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`, {
      method: "DELETE",
    });
  } catch {
    // Ignore network errors on best-effort cancel
  }
}
