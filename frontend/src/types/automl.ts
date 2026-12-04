export type ProblemType = "classification" | "regression";

export type JobStatus = "queued" | "running" | "done" | "failed";

export type F1Average = "weighted" | "macro";

export interface DatasetInfo {
  rows: number;
  columns: number;
  analyzed_rows?: number;
  feature_count_after_encoding?: number;
  dropped_columns: string[];
}

export interface BestModel {
  name: string;
  tuned?: boolean;
  metrics: Record<string, number>;
}

export interface LeaderboardEntry {
  model: string;
  metrics: Record<string, number>;
  cv_score: number;
  train_seconds: number;
  status: string;
  tuned?: boolean;
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number;
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][];
}

export interface PredictionSamplePoint {
  actual: number;
  predicted: number;
}

export interface AutoMLResult {
  problem_type: ProblemType;
  target_column: string;
  reasoning: string;
  dataset_info: DatasetInfo;
  preprocessing_report: string[];
  best_model: BestModel;
  leaderboard: LeaderboardEntry[];
  feature_importance: FeatureImportanceItem[];
  confusion_matrix?: ConfusionMatrixData | null;
  predictions_sample?: PredictionSamplePoint[] | null;
  warnings: string[];
}

export interface JobStatusResponse {
  job_id: string;
  status: JobStatus;
  progress: string;
  result: AutoMLResult | null;
  error: string | null;
}

export interface CsvPreviewData {
  headers: string[];
  rows: string[][];
  approxRowCount: number;
  isTruncatedCount: boolean;
}
