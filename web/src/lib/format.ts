export const percent = (share: number, digits = 1) => `${(100 * share).toFixed(digits)}%`;

export const count = (n: number) => n.toLocaleString("en-US");

export const FUSION = {
  none: "None, image only",
  concat: "Concatenation",
  film: "FiLM",
  cross_attention: "Cross-attention",
};

export const LOSS = {
  ctc_only: "Text only",
  fixed: "Fixed weights",
  uncertainty: "Learned uncertainty",
  gradnorm: "GradNorm",
};

export const LANGUAGE = { en: "English", es: "Spanish", fr: "French", de: "German" };

export function duration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

/** "16 Dec, 10:32" */
export const moment = (time: string) =>
  new Date(time).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });

/** Round numbers for an axis. */
export function ticks(low: number, high: number, about = 4): number[] {
  const rough = (high - low) / about || 1;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough) ?? power;
  const found = [];
  for (let t = Math.ceil(low / step - 1e-9) * step; t <= high + step * 1e-6; t += step)
    found.push(Number(t.toPrecision(6)));
  return found;
}
