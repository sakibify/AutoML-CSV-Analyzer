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

export interface NumericSchemaFeature {
  name: string;
  type: "numeric";
  min: number;
  max: number;
  median: number;
  step: number;
  nullable: boolean;
}

export interface CategoricalSchemaFeature {
  name: string;
  type: "categorical";
  categories: string[];
  nullable: boolean;
}

export interface TextSchemaFeature {
  name: string;
  type: "text";
  nullable: boolean;
}

export type SchemaFeature =
  | NumericSchemaFeature
  | CategoricalSchemaFeature
  | TextSchemaFeature;

export interface ModelSchema {
  problem_type: ProblemType;
  target_column: string;
  classes?: string[];
  features: SchemaFeature[];
}

export interface ClassProbabilityItem {
  label: string;
  p: number;
}

export interface ClassificationPredictResponse {
  problem_type: "classification";
  prediction: string;
  confidence: number;
  probabilities: ClassProbabilityItem[];
  warnings: string[];
}

export interface RegressionPredictResponse {
  problem_type: "regression";
  prediction: number;
  warnings: string[];
}

export type PredictResponse = ClassificationPredictResponse | RegressionPredictResponse;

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
  schema?: ModelSchema | null;
  predict_available?: boolean;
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
