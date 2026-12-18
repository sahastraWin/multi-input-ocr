"use client";

import { Check, Shuffle, Upload } from "lucide-react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useRef, useState } from "react";
import { toast } from "sonner";

import { PageTitle } from "@/components/page-title";
import { RunPicker } from "@/components/run-picker";
import { SortedLine } from "@/components/sorted-line";
import { Failed, Loading } from "@/components/states";
import { Button } from "@/components/ui/button";
import { useAnswer } from "@/components/use-answer";
import { useApi } from "@/components/use-api";
import { api } from "@/lib/api";
import { LANGUAGE, percent } from "@/lib/format";
import { align } from "@/lib/reading";
import type { Answer, Damage, Font, Summary, Typed } from "@/lib/types";
import { cn } from "@/lib/utils";

const CLEAN: Damage = {
  font_size: 32,
  blur_sigma: 0,
  noise_rate: 0,
  rotation_deg: 0,
  has_underline: false,
  has_strikethrough: false,
  brightness_factor: 1,
};

const HEAVY: Damage = {
  ...CLEAN,
  blur_sigma: 1.1,
  noise_rate: 0.035,
  rotation_deg: -3.5,
  brightness_factor: 0.7,
};

const START: Typed = {
  text: "Straße nach Köln",
  font: "roboto-regular",
  damage: HEAVY,
  seed: 1,
};

const PRESETS: [string, Damage][] = [
  ["None", CLEAN],
  ["Light", { ...CLEAN, blur_sigma: 0.4, noise_rate: 0.008, rotation_deg: 1 }],
  ["Heavy", HEAVY],
];

const same = (a: Damage, b: Damage) =>
  (Object.keys(CLEAN) as (keyof Damage)[]).every((key) => a[key] === b[key]);

const SLIDERS = [
  ["blur_sigma", "Blur", 0, 1.5, 0.05, (v: number) => v.toFixed(2)],
  ["noise_rate", "Noise", 0, 0.05, 0.001, (v: number) => percent(v)],
  ["rotation_deg", "Rotation", -5, 5, 0.1, (v: number) => `${v.toFixed(1)}°`],
  ["font_size", "Font size", 16, 48, 1, (v: number) => `${v} px`],
  ["brightness_factor", "Brightness", 0.6, 1.2, 0.01, (v: number) => percent(v, 0)],
] as const;

type Told = "true" | "unknown" | "wrong";
type Decoder = "greedy" | "beam" | "beam_lm";

function Choice<T extends string>({
  legend,
  name,
  value,
  options,
  onChange,
}: {
  legend: string;
  name: string;
  value: T;
  options: readonly (readonly [T, string])[];
  onChange: (value: T) => void;
}) {
  return (
    <fieldset className="min-w-0">
      <legend className="mb-1.5 font-medium">{legend}</legend>
      <div className="bg-muted grid auto-cols-fr grid-flow-col rounded-md p-1">
        {options.map(([id, label]) => (
          <label
            key={id}
            className="has-checked:bg-popover dark:has-checked:bg-input has-focus-visible:ring-ring/60 text-muted-foreground has-checked:text-foreground flex min-h-9 cursor-pointer items-center justify-center rounded-sm px-2 text-center leading-tight font-medium has-checked:shadow-xs has-focus-visible:ring-3"
          >
            <input
              type="radio"
              name={name}
              className="sr-only"
              checked={value === id}
              onChange={() => onChange(id)}
            />
            {label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

/** The text, with a mark wherever it differs from what is printed. */
function Text({ read, truth }: { read: string; truth: string | null }) {
  if (!read && !truth) return <span className="text-muted-foreground">Nothing</span>;
  const pieces = truth === null ? [{ read, truth: read }] : align(read, truth);
  return pieces.map((p, i) =>
    p.read === p.truth ? (
      <span key={i}>{p.read}</span>
    ) : (
      <mark
        key={i}
        className="bg-smudge text-foreground rounded-xs"
        title={
          !p.read ? `${p.truth} is missing` : !p.truth ? "Not in the line" : `Should be ${p.truth}`
        }
      >
        {p.read ? (
          p.read
        ) : (
          <del className="text-muted-foreground">{p.truth === " " ? "␣" : p.truth}</del>
        )}
      </mark>
    ),
  );
}

function Shares({ title, shares }: { title: string; shares: [string, number][] }) {
  const best = Math.max(...shares.map(([, v]) => v));
  return (
    <section>
      <h2 className="mb-2 font-medium">{title}</h2>
      <dl className="grid gap-1.5">
        {shares.map(([name, share]) => (
          <div
            key={name}
            className={cn(
              "figures grid grid-cols-[4.5rem_1fr_2.75rem] items-center gap-2",
              share === best ? "font-medium" : "text-muted-foreground",
            )}
          >
            <dt>{name}</dt>
            <dd aria-hidden className="bg-muted h-2">
              <span
                className={cn("block h-full", share === best ? "bg-foreground" : "bg-blank")}
                style={{ width: percent(share) }}
              />
            </dd>
            <dd className="text-right">{percent(share, 0)}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

function Reader({ runs, fonts }: { runs: Summary[]; fonts: Font[] }) {
  const asked = useSearchParams().get("run");
  const best = runs
    .filter((r) => r.config.fusion !== "none")
    .reduce((a, b) => (b.test.true.cer < a.test.true.cer ? b : a), runs[0]);
  const [runId, setRunId] = useState(runs.find((r) => r.id === asked)?.id ?? best.id);
  const [typed, setTyped] = useState(START);
  const [upload, setUpload] = useState<{ name: string; url: string } | null>(null);
  const [told, setTold] = useState<Told>("true");
  const [decoder, setDecoder] = useState<Decoder>("greedy");
  const [over, setOver] = useState(false);
  const file = useRef<HTMLInputElement>(null);

  const run = runs.find((r) => r.id === runId)!;
  const blind = run.config.fusion === "none";
  const source = upload ? { image: upload.url } : typed.text.trim() ? { typed, told } : null;
  const { data, error } = useAnswer<Answer>(
    "/read",
    source && { run_id: runId, decoder, width: 10, ...source },
  );
  const prediction = data?.prediction;
  const damage = (changes: Partial<Damage>) =>
    setTyped((t) => ({ ...t, damage: { ...t.damage, ...changes } }));

  const draw = async (split: "test" | "new_fonts") => {
    try {
      const index = Math.floor(Math.random() * 1000);
      const found = await api<{ typed: Typed }>(`/sample?split=${split}&index=${index}`);
      setTyped(found.typed);
      setUpload(null);
    } catch (problem) {
      toast.error((problem as Error).message);
    }
  };
  const open = (picked: File | undefined) => {
    if (!picked) return;
    if (picked.size > 5_000_000) {
      toast.error("The image is too large. 5 MB are the limit.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => setUpload({ name: picked.name, url: String(reader.result) });
    reader.onerror = () => toast.error("This file cannot be read.");
    reader.readAsDataURL(picked);
  };

  return (
    <div className="grid gap-5">
      <PageTitle title="Read a damaged line">
        Print a line, damage it, and watch a neural network read it in 64 steps. Then tell it the
        truth about the damage, nothing, or a lie.
      </PageTitle>
      <div className="flex flex-wrap items-center gap-3">
        <RunPicker runs={runs} value={runId} onChange={setRunId} />
        <div className="flex flex-wrap gap-2 sm:ml-auto">
          <Button variant="outline" className="h-10 px-3" onClick={() => void draw("test")}>
            <Shuffle /> Test line
          </Button>
          <Button variant="outline" className="h-10 px-3" onClick={() => void draw("new_fonts")}>
            <Shuffle /> New font
          </Button>
          <Button variant="outline" className="h-10 px-3" onClick={() => file.current?.click()}>
            <Upload /> Open image
          </Button>
          <input
            ref={file}
            type="file"
            accept="image/*"
            className="sr-only"
            tabIndex={-1}
            aria-label="Image file"
            onChange={(e) => {
              open(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </div>
      </div>

      <section
        className={cn(
          "bg-card rounded-md p-4 shadow-[0_1px_2px_rgb(0_0_0/0.12),0_6px_20px_-8px_rgb(0_0_0/0.25)] sm:p-7",
          over && "ring-ring ring-3",
        )}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          open(e.dataTransfer.files[0]);
        }}
      >
        {data && prediction ? (
          <>
            <SortedLine
              image={data.image}
              alt={data.truth ? `Printed line: ${data.truth}` : "The opened image"}
              steps={prediction.steps}
              attention={prediction.attention}
            />
            <div className="mt-5 flex flex-wrap items-end justify-between gap-x-8 gap-y-3 border-t pt-5">
              <dl className="grid min-w-0 grid-cols-[auto_minmax(0,1fr)] items-baseline gap-x-4 gap-y-1">
                {data.truth !== null && (
                  <>
                    <dt className="text-muted-foreground">Printed</dt>
                    <dd className="font-print text-muted-foreground text-base break-words whitespace-pre-wrap">
                      {data.truth}
                    </dd>
                  </>
                )}
                <dt className="text-muted-foreground">Read</dt>
                <dd
                  className="font-print text-2xl font-medium break-words whitespace-pre-wrap sm:text-4xl"
                  aria-live="polite"
                >
                  <Text read={prediction.text} truth={data.truth} />
                </dd>
              </dl>
              <p className="text-muted-foreground figures flex items-center gap-3">
                {data.errors !== null && (
                  <span
                    className={cn(
                      "flex items-center gap-1.5 font-medium",
                      data.errors ? "text-destructive" : "text-foreground",
                    )}
                  >
                    {data.errors === 0 && <Check className="size-4" aria-hidden />}
                    {data.errors === 0
                      ? "No mistakes"
                      : `${data.errors} ${data.errors === 1 ? "mistake" : "mistakes"}`}
                  </span>
                )}
                <span>{prediction.milliseconds.toFixed(0)} ms</span>
              </p>
            </div>
            {data.warning && <p className="text-destructive mt-2">{data.warning}</p>}
          </>
        ) : (
          !error && <p className="text-muted-foreground py-24 text-center">Reading</p>
        )}
        {error && (
          <p className="text-destructive mt-3 font-medium" role="alert">
            {error}
          </p>
        )}
      </section>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <section className="bg-card grid content-start gap-5 rounded-md p-4 sm:p-6">
          {upload ? (
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="min-w-0 truncate">
                <span className="font-medium">{upload.name}</span>
                <span className="text-muted-foreground">
                  {" "}
                  Nobody knows its metadata, so the model is told nothing.
                </span>
              </p>
              <Button variant="outline" className="h-10 px-3" onClick={() => setUpload(null)}>
                Back to typing
              </Button>
            </div>
          ) : (
            <>
              <div className="grid gap-4 sm:grid-cols-[minmax(0,1fr)_13rem]">
                <label className="grid gap-1.5">
                  <span className="font-medium">Line to print</span>
                  <input
                    className="field font-print text-base"
                    value={typed.text}
                    maxLength={40}
                    spellCheck={false}
                    onChange={(e) => setTyped((t) => ({ ...t, text: e.target.value }))}
                  />
                </label>
                <label className="grid gap-1.5">
                  <span className="font-medium">Font</span>
                  <select
                    className="field"
                    value={typed.font}
                    onChange={(e) => setTyped((t) => ({ ...t, font: e.target.value }))}
                  >
                    {[true, false].map((seen) => (
                      <optgroup
                        key={String(seen)}
                        label={seen ? "Used in training" : "New to the models"}
                      >
                        {fonts
                          .filter((f) => f.seen === seen)
                          .map((f) => (
                            <option key={f.id} value={f.id}>
                              {f.name}
                              {f.bold && " bold"}
                            </option>
                          ))}
                      </optgroup>
                    ))}
                  </select>
                </label>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-t pt-4">
                <h2 className="text-base font-bold">Damage</h2>
                <div className="flex gap-2" role="group" aria-label="Ready-made damage">
                  {PRESETS.map(([name, preset]) => (
                    <Button
                      key={name}
                      variant={same(typed.damage, preset) ? "default" : "outline"}
                      className="h-10 px-4"
                      aria-pressed={same(typed.damage, preset)}
                      onClick={() => damage(preset)}
                    >
                      {name}
                    </Button>
                  ))}
                </div>
              </div>
              <div className="grid gap-x-8 gap-y-2 sm:grid-cols-2">
                {SLIDERS.map(([key, label, min, max, step, show]) => (
                  <label key={key} className="grid grid-cols-[1fr_auto]">
                    <span className="font-medium">{label}</span>
                    <span className="text-muted-foreground figures">{show(typed.damage[key])}</span>
                    <input
                      type="range"
                      className="slider col-span-2"
                      min={min}
                      max={max}
                      step={step}
                      value={typed.damage[key]}
                      onChange={(e) => damage({ [key]: Number(e.target.value) })}
                    />
                  </label>
                ))}
                <div className="flex flex-wrap items-center gap-x-5">
                  {(
                    [
                      ["has_underline", "Underline"],
                      ["has_strikethrough", "Strikethrough"],
                    ] as const
                  ).map(([key, label]) => (
                    <label
                      key={key}
                      className="flex h-10 cursor-pointer items-center gap-2 font-medium"
                    >
                      <input
                        type="checkbox"
                        className="accent-foreground size-4"
                        checked={typed.damage[key]}
                        onChange={(e) => damage({ [key]: e.target.checked })}
                      />
                      {label}
                    </label>
                  ))}
                </div>
              </div>
              <div>
                <Choice
                  legend="What the model is told about the damage"
                  name="told"
                  value={told}
                  onChange={setTold}
                  options={
                    [
                      ["true", "The truth"],
                      ["unknown", "Nothing"],
                      ["wrong", "The opposite"],
                    ] as const
                  }
                />
                <p className="text-muted-foreground mt-2">
                  {blind ? (
                    "This model only looks at the image, so this changes nothing."
                  ) : (
                    <>
                      Does being told help?{" "}
                      <Link
                        className="text-foreground font-medium underline underline-offset-4"
                        href="/compare"
                      >
                        See the measurements
                      </Link>
                    </>
                  )}
                </p>
              </div>
            </>
          )}
        </section>

        <section className="bg-card grid content-start gap-6 rounded-md p-4 sm:p-6">
          <div>
            <Choice
              legend="Decoder"
              name="decoder"
              value={decoder}
              onChange={setDecoder}
              options={
                [
                  ["greedy", "Greedy"],
                  ["beam", "Beam"],
                  ["beam_lm", "Beam + language"],
                ] as const
              }
            />
            {decoder !== "greedy" && prediction && prediction.candidates.length > 1 && (
              <ol className="figures mt-3 grid gap-1">
                {prediction.candidates.slice(0, 5).map((c, i) => (
                  <li key={c.text} className="flex justify-between gap-4">
                    <span
                      className={cn(
                        "font-print min-w-0 truncate whitespace-pre",
                        i ? "text-muted-foreground" : "font-medium",
                      )}
                    >
                      {c.text || "Nothing"}
                    </span>
                    <span className="text-muted-foreground">{percent(c.share)}</span>
                  </li>
                ))}
              </ol>
            )}
          </div>
          {prediction?.quality && prediction.language ? (
            <>
              <Shares
                title="Quality of the image"
                shares={[
                  ["High", prediction.quality.high],
                  ["Medium", prediction.quality.medium],
                  ["Low", prediction.quality.low],
                ]}
              />
              <Shares
                title="Language"
                shares={(Object.keys(LANGUAGE) as (keyof typeof LANGUAGE)[]).map((l) => [
                  LANGUAGE[l],
                  prediction.language![l],
                ])}
              />
            </>
          ) : (
            prediction && (
              <p className="text-muted-foreground">
                This model was trained to read only. It says nothing about quality and language.
              </p>
            )
          )}
        </section>
      </div>
    </div>
  );
}

function Page() {
  const runs = useApi<Summary[]>("/runs");
  const fonts = useApi<Font[]>("/fonts");
  const error = runs.error ?? fonts.error;
  if (error)
    return (
      <Failed
        message={error}
        onRetry={() => {
          runs.reload();
          fonts.reload();
        }}
      />
    );
  if (!runs.data || !fonts.data) return <Loading what="models" />;
  if (!runs.data.length)
    return <p className="py-24 text-center">There is no model yet. Train one first.</p>;
  return <Reader runs={runs.data} fonts={fonts.data} />;
}

export default function ReadPage() {
  return (
    <Suspense fallback={<Loading what="models" />}>
      <Page />
    </Suspense>
  );
}
