"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { toast } from "sonner";

import { LossChart } from "@/components/loss-chart";
import { PageTitle } from "@/components/page-title";
import { Failed, Loading } from "@/components/states";
import { Button } from "@/components/ui/button";
import { useApi } from "@/components/use-api";
import { api } from "@/lib/api";
import { count, duration, FUSION, LOSS, percent } from "@/lib/format";
import type { Config, DataState, Job } from "@/lib/types";

const STAGE: Record<string, string> = {
  data: "Drawing images",
  loading: "Loading the images",
  training: "Training",
  measuring: "Reading the test images",
};

const FUSION_HINT: Record<Config["fusion"], string> = {
  none: "Reads the image and ignores the metadata.",
  concat: "Adds the metadata to each of the 64 steps.",
  film: "The metadata scales and shifts every image feature.",
  cross_attention: "The metadata looks over the 64 steps and adds what it finds.",
};
const LOSS_HINT: Record<Config["loss"], string> = {
  ctc_only: "Learns to read and nothing else.",
  fixed: "Reading counts 1, the others as set below.",
  uncertainty: "The model learns the weights. Unreliable in the comparison.",
  gradnorm: "Evens out the gradients. Did not learn to read in the comparison.",
};

const LIMITS = {
  epochs: [1, 200],
  learning_rate: [0.000001, 1],
  batch_size: [2, 512],
  lstm_layers: [1, 4],
  metadata_dropout: [0, 0.99],
  quality_weight: [0, 10],
  language_weight: [0, 10],
  seed: [0, 2147483647],
} as const;
type Name = keyof typeof LIMITS;
const FRACTIONS: Name[] = [
  "learning_rate",
  "metadata_dropout",
  "quality_weight",
  "language_weight",
];

function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <div>
      <label className="grid content-start gap-1">
        <span className="font-medium">{label}</span>
        {children}
      </label>
      {hint && <p className="text-muted-foreground mt-1.5 text-xs leading-snug">{hint}</p>}
    </div>
  );
}

function Settings({
  presets,
  ready,
  onStart,
}: {
  presets: Config[];
  ready: boolean;
  onStart: (config: Config) => Promise<void>;
}) {
  const [config, setConfig] = useState<Config>({ ...presets[0], name: "My model" });
  const [texts, setTexts] = useState<Partial<Record<Name, string>>>({});
  const [busy, setBusy] = useState(false);
  const set = (changes: Partial<Config>) => setConfig((c) => ({ ...c, ...changes }));

  const used = (name: Name) =>
    name === "quality_weight" || name === "language_weight"
      ? config.loss === "fixed"
      : name !== "metadata_dropout" || config.fusion !== "none";
  const wrong = (name: Name) => {
    const text = texts[name];
    if (text === undefined || !used(name)) return false;
    const [low, high] = LIMITS[name];
    const value = Number(text);
    return (
      !text.trim() ||
      !(value >= low && value <= high) ||
      (!FRACTIONS.includes(name) && !Number.isInteger(value))
    );
  };
  const number = (name: Name, label: string) =>
    used(name) && (
      <Field label={label}>
        <input
          className="field figures"
          inputMode="decimal"
          value={texts[name] ?? String(config[name])}
          aria-invalid={wrong(name)}
          onChange={(e) => {
            const text = e.target.value;
            setTexts((n) => ({ ...n, [name]: text }));
            if (text.trim() && Number.isFinite(Number(text))) set({ [name]: Number(text) });
          }}
        />
        {wrong(name) && (
          <span className="text-destructive text-xs">
            {FRACTIONS.includes(name) ? "From" : "A whole number from"} {LIMITS[name][0]} to{" "}
            {LIMITS[name][1]}
          </span>
        )}
      </Field>
    );
  const names = Object.keys(LIMITS) as Name[];
  const invalid = !config.name.trim() || names.some(wrong);

  return (
    <form
      className="bg-card rounded-md p-4 sm:p-6"
      onSubmit={async (event) => {
        event.preventDefault();
        if (invalid || !ready) return;
        setBusy(true);
        // A hidden field could hold a value that is out of range.
        const unused = Object.fromEntries(
          names.filter((n) => !used(n)).map((n) => [n, presets[0][n]]),
        );
        await onStart({ ...config, ...unused, name: config.name.trim() });
        setBusy(false);
      }}
    >
      <h2 className="mb-4 text-lg font-bold">Train a model</h2>
      <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2 lg:grid-cols-4">
        <Field label="Name">
          <input
            className="field"
            value={config.name}
            maxLength={40}
            onChange={(e) => set({ name: e.target.value.replace(/[^\p{L}\p{N}_ .+-]/gu, "") })}
          />
        </Field>
        <Field label="How metadata comes in" hint={FUSION_HINT[config.fusion]}>
          <select
            className="field"
            value={config.fusion}
            onChange={(e) => set({ fusion: e.target.value as Config["fusion"] })}
          >
            {Object.entries(FUSION).map(([id, label]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Weights of the tasks" hint={LOSS_HINT[config.loss]}>
          <select
            className="field"
            value={config.loss}
            onChange={(e) => set({ loss: e.target.value as Config["loss"] })}
          >
            {Object.entries(LOSS).map(([id, label]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Size of the network">
          <select
            className="field"
            value={config.width}
            onChange={(e) => set({ width: Number(e.target.value) })}
          >
            <option value={0.125}>An eighth, for a quick try</option>
            <option value={0.25}>A quarter, as in Compare</option>
            <option value={0.5}>Half, 3 times slower</option>
            <option value={1}>Full, 10 times slower</option>
          </select>
        </Field>
      </div>
      <h3 className="mt-6 mb-3 border-t pt-5 font-bold">Training settings</h3>
      <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2 lg:grid-cols-4">
        {number("epochs", "Epochs")}
        {number("learning_rate", "Highest learning rate")}
        {number("batch_size", "Images per step")}
        {number("lstm_layers", "LSTM layers")}
        {number("quality_weight", "Weight of quality")}
        {number("language_weight", "Weight of language")}
        {number("metadata_dropout", "Share of images without metadata")}
        {number("seed", "Seed")}
      </div>
      <div className="mt-6 flex flex-wrap items-center gap-4">
        <Button
          type="submit"
          className="h-11 w-full px-6 sm:w-auto"
          disabled={invalid || busy || !ready}
        >
          Start training
        </Button>
        {!ready && <p className="text-muted-foreground">Draw the images first.</p>}
      </div>
    </form>
  );
}

function Data({ data, onMake }: { data: DataState; onMake: (train: number) => Promise<void> }) {
  const [size, setSize] = useState(8000);
  const [busy, setBusy] = useState(false);
  return (
    <section className="bg-card flex flex-wrap items-end justify-between gap-4 rounded-md p-4 sm:p-6">
      <div>
        <h2 className="text-lg font-bold">Images</h2>
        <p className="text-muted-foreground figures mt-1 max-w-prose">
          {data.ready
            ? `${count(data.images.train)} for training, ${count(data.images.val)} for validation, ${count(data.images.test + data.images.new_fonts)} for tests. Drawing new ones replaces them.`
            : "There are none yet. They are drawn on this computer, in about half a minute."}
        </p>
      </div>
      <div className="flex w-full gap-2 sm:w-auto">
        <select
          className="field"
          aria-label="Training images"
          value={size}
          onChange={(e) => setSize(Number(e.target.value))}
        >
          {[1000, 8000, 20000].map((n) => (
            <option key={n} value={n}>
              {count(n)} for training
            </option>
          ))}
        </select>
        <Button
          variant={data.ready ? "outline" : "default"}
          className="h-10 px-4"
          disabled={busy}
          onClick={async () => {
            setBusy(true);
            await onMake(size);
            setBusy(false);
          }}
        >
          Draw images
        </Button>
      </div>
    </section>
  );
}

function Progress({ job, onStop }: { job: Job; onStop: () => void }) {
  const { config, epochs } = job;
  const done = epochs.length;
  const average = done ? epochs.reduce((s, e) => s + e.seconds, 0) / done : 0;
  const stoppable = job.stage === "training" || job.stage === "data";
  return (
    <section className="bg-card rounded-md p-4 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-lg font-bold">{config ? config.name : "Images"}</h2>
          <p className="text-muted-foreground figures mt-0.5" aria-live="polite">
            {job.stopping ? "Stopping" : STAGE[job.stage]}
            {job.stage === "training" &&
              !job.stopping &&
              config &&
              done > 0 &&
              `, epoch ${Math.min(done + 1, config.epochs)} of ${config.epochs}, about ${duration(average * (config.epochs - done))} left`}
          </p>
        </div>
        {stoppable && (
          <Button variant="outline" className="h-10 px-4" onClick={onStop} disabled={job.stopping}>
            Stop
          </Button>
        )}
      </div>
      {job.stage === "data" ? (
        <div className="my-10">
          <progress
            className="[&::-webkit-progress-bar]:bg-muted [&::-webkit-progress-value]:bg-phosphor [&::-moz-progress-bar]:bg-phosphor bg-muted block h-3 w-full appearance-none"
            value={job.images_done}
            max={job.images_total || 1}
            aria-label="Images drawn"
          />
          <p className="figures mt-2">
            {count(job.images_done)} of {count(job.images_total)}
          </p>
        </div>
      ) : config && done > 0 ? (
        <>
          <p className="figures mt-5 mb-6">
            <span className="text-5xl font-bold tracking-tight">
              {percent(epochs[done - 1].val_cer)}
            </span>{" "}
            <span className="text-muted-foreground">of the characters in new images are wrong</span>
          </p>
          <LossChart config={config} epochs={epochs} />
        </>
      ) : (
        <p className="text-muted-foreground py-20 text-center">
          The first result comes after one epoch, in about half a minute.
        </p>
      )}
    </section>
  );
}

export default function Train() {
  const router = useRouter();
  const presets = useApi<Config[]>("/presets");
  const data = useApi<DataState>("/data");
  const [job, setJob] = useState<Job | null>(null);
  const [watching, setWatching] = useState(false);
  const running = job?.status === "running";
  const reloadData = data.reload;

  useEffect(() => {
    if (!presets.data) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const look = async () => {
      const state = await api<Job>("/training").catch(() => null);
      if (!alive) return;
      if (state) {
        setJob(state);
        if (state.status === "running") setWatching(true);
        else reloadData();
      }
      if (!state || state.status === "running") timer = setTimeout(look, 700);
    };
    void look();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [presets.data, running, reloadData]);

  useEffect(() => {
    if (watching && job?.status === "done" && job.run_id) router.push(`/runs/${job.run_id}`);
  }, [watching, job, router]);

  const error = presets.error ?? data.error;
  if (error)
    return (
      <Failed
        message={error}
        onRetry={() => {
          presets.reload();
          data.reload();
        }}
      />
    );
  if (!presets.data || !job || !data.data) return <Loading what="settings" />;
  const call = async (path: string, method: "POST" | "DELETE", body?: unknown) => {
    try {
      setJob(await api<Job>(path, body, method));
      if (method === "POST") setWatching(true);
    } catch (problem) {
      toast.error((problem as Error).message);
    }
  };
  return (
    <div className="grid grid-cols-1 gap-5">
      <PageTitle title="Train your own">
        Draw the images, choose how the metadata comes in, and follow the training epoch by epoch.
        The finished model appears in Read and Compare.
      </PageTitle>
      {job.status === "failed" && (
        <p className="bg-card text-destructive rounded-md p-4 font-medium" role="alert">
          {job.problem}
        </p>
      )}
      {running || (watching && job.status === "done" && job.run_id) ? (
        <Progress job={job} onStop={() => void call("/training", "DELETE")} />
      ) : (
        <>
          <Data
            data={data.data}
            onMake={(train) =>
              call("/data", "POST", { train, other: Math.min(1000, Math.round(train / 4)) })
            }
          />
          <Settings
            presets={presets.data}
            ready={data.data.ready}
            onStart={(config) => call("/training", "POST", config)}
          />
        </>
      )}
    </div>
  );
}
