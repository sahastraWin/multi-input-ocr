export interface Config {
  name: string;
  fusion: "none" | "concat" | "film" | "cross_attention";
  loss: "ctc_only" | "fixed" | "uncertainty" | "gradnorm";
  width: number;
  lstm_layers: number;
  dropout: number;
  metadata_dropout: number;
  heads_see_metadata: boolean;
  quality_weight: number;
  language_weight: number;
  learning_rate: number;
  weight_decay: number;
  batch_size: number;
  epochs: number;
  clip_norm: number;
  seed: number;
}

export interface Reading {
  cer: number;
  wer: number;
  exact: number;
}

export interface Scores {
  true: Reading;
  unknown: Reading;
  swapped: Reading;
  quality_accuracy: number | null;
  language_accuracy: number | null;
}

export interface Epoch {
  epoch: number;
  /** Text, quality, language. Only text if the model has no other task. */
  losses: number[];
  weights: number[];
  val_loss: number;
  val_cer: number;
  val_wer: number;
  learning_rate: number;
  grad_norm: number;
  seconds: number;
}

export interface Summary {
  id: string;
  created_at: string;
  config: Config;
  pretrained: boolean;
  epochs: number;
  seconds: number;
  parameters: number;
  training_images: number;
  test: Scores;
  new_fonts: Scores;
  warning: string | null;
}

export interface Run extends Omit<Summary, "epochs" | "pretrained"> {
  epochs: Epoch[];
  best_epoch: number;
  cancelled: boolean;
  by_damage: { damage: string; group: string; images: number; cer: number }[];
  confusions: { truth: string; read: string; times: number }[];
}

export interface Job {
  status: "idle" | "running" | "done" | "failed";
  stage: string;
  config: Config | null;
  epochs: Epoch[];
  run_id: string | null;
  problem: string | null;
  stopping: boolean;
  images_done: number;
  images_total: number;
}

export interface DataState {
  ready: boolean;
  images: Record<"train" | "val" | "test" | "new_fonts", number>;
}

export interface Damage {
  font_size: number;
  blur_sigma: number;
  noise_rate: number;
  rotation_deg: number;
  has_underline: boolean;
  has_strikethrough: boolean;
  brightness_factor: number;
}

export interface Typed {
  text: string;
  font: string;
  damage: Damage;
  seed: number;
}

export interface Font {
  id: string;
  name: string;
  bold: boolean;
  seen: boolean;
}

export interface Step {
  /** "" is the blank. */
  character: string;
  probability: number;
  second: string;
  second_probability: number;
}

export interface Answer {
  image: string;
  truth: string | null;
  errors: number | null;
  cer: number | null;
  warning: string | null;
  prediction: {
    text: string;
    greedy: string;
    steps: Step[];
    candidates: { text: string; share: number }[];
    quality: Record<"low" | "medium" | "high", number> | null;
    language: Record<"en" | "es" | "fr" | "de", number> | null;
    attention: number[] | null;
    milliseconds: number;
  };
}

export interface Spread {
  mean: number;
  std: number;
}

type Told = "true" | "unknown" | "swapped";
type Split = "test" | "new_fonts";

export type BenchmarkRow = {
  config: string;
  name: string;
  fusion: Config["fusion"];
  loss: Config["loss"];
  run: string;
  seeds: number;
  parameters: number;
  seconds: Spread;
} & Record<`${Split}_${Told}_${"cer" | "wer" | "exact"}`, Spread> &
  Partial<
    Record<
      `${Split}_${"quality" | "language"}` | `weight_${"text" | "quality" | "language"}`,
      Spread
    >
  >;

export interface Benchmark {
  measured_at: string;
  machine: string;
  torch: string;
  images: Record<string, number>;
  configs: BenchmarkRow[];
  heads_see_metadata: Record<string, number>;
  decoding: {
    run: string;
    best: { weight: number; bonus: number; cer: number };
    rows: {
      split: Split;
      decoder: "greedy" | "beam" | "beam_lm";
      width: number;
      cer: number;
      wer: number;
      exact: number;
      milliseconds: number;
    }[];
  };
}
