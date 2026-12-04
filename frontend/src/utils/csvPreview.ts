import type { CsvPreviewData } from "../types/automl";

export function formatBytes(bytes: number): string {
  if (bytes === 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / Math.pow(1024, idx);
  return `${value.toFixed(idx === 0 ? 0 : 2)} ${units[idx]}`;
}

function parseCsvLine(line: string): string[] {
  const fields: string[] = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      fields.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  fields.push(current.trim());
  return fields;
}

export async function extractCsvPreview(file: File, maxPreviewRows = 5): Promise<CsvPreviewData> {
  const sliceSize = Math.min(file.size, 256 * 1024);
  const rawChunk = await file.slice(0, sliceSize).text();
  const normalized = rawChunk.replace(/^\uFEFF/, "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const rawLines = normalized.split("\n").filter((line) => line.trim().length > 0);

  if (rawLines.length === 0) {
    return { headers: [], rows: [], approxRowCount: 0, isTruncatedCount: false };
  }

  // If the last line in a partial chunk was cut mid-row, drop that trailing partial line for counting
  const isChunked = file.size > sliceSize;
  const usableLines = isChunked && rawLines.length > 2 ? rawLines.slice(0, -1) : rawLines;

  const headers = parseCsvLine(usableLines[0]).map((h, i) => h || `column_${i + 1}`);
  const dataLines = usableLines.slice(1);
  const previewRows = dataLines.slice(0, maxPreviewRows).map((line) => {
    const parsed = parseCsvLine(line);
    return headers.map((_, idx) => parsed[idx] ?? "");
  });

  return {
    headers,
    rows: previewRows,
    approxRowCount: dataLines.length,
    isTruncatedCount: isChunked,
  };
}
