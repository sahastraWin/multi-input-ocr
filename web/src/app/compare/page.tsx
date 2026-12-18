"use client";

import Link from "next/link";

import { PageTitle } from "@/components/page-title";
import { Failed, Loading } from "@/components/states";
import { useApi } from "@/components/use-api";
import { count, duration, FUSION, LOSS, moment, percent } from "@/lib/format";
import type { Benchmark, BenchmarkRow, Spread, Summary } from "@/lib/types";
import { cn } from "@/lib/utils";

const TH = "px-3 pb-2 text-right font-medium text-muted-foreground align-bottom";
const TD = "border-t px-3 py-2.5 text-right whitespace-nowrap";

const spread = (s: Spread | undefined, digits = 1) =>
  s === undefined ? (
    "-"
  ) : (
    <>
      {(100 * s.mean).toFixed(digits)}
      {s.std > 0 && (
        <span className="text-muted-foreground text-xs"> ± {(100 * s.std).toFixed(digits)}</span>
      )}
    </>
  );

/** What the tables below come down to. */
function Findings({ benchmark, working }: { benchmark: Benchmark; working: BenchmarkRow[] }) {
  const alone = working.find((r) => r.config === "baseline_cnn");
  const fused = working.filter((r) => r.fusion !== "none");
  const decoded = (name: string) =>
    benchmark.decoding.rows.find((d) => d.split === "test" && d.decoder === name && d.width === 10);
  const [beam, language] = [decoded("beam"), decoded("beam_lm")];
  if (!alone || !fused.length || !beam || !language) return null;
  const best = fused.reduce((a, b) => (b.test_true_cer.mean < a.test_true_cer.mean ? b : a));
  const close =
    Math.abs(alone.test_true_cer.mean - best.test_true_cer.mean) < alone.test_true_cer.std;
  const lie = Math.max(...fused.map((r) => r.test_swapped_cer.mean - r.test_true_cer.mean));
  const findings = [
    [
      percent(best.test_true_cer.mean, 2),
      `of the characters are wrong with the best fusion, ${best.name}. The image alone gets ${percent(alone.test_true_cer.mean, 2)}${close ? ", so the difference is within the spread" : ""}.`,
    ],
    [
      `${(100 * lie).toFixed(2)} points`,
      "is the most it costs to give a model the metadata of another image. The damage is already visible.",
    ],
    [
      percent(1 - language.cer / beam.cer, 0),
      "fewer wrong characters when beam search also asks a small language model.",
    ],
  ];
  return (
    <section
      aria-label="Findings"
      className="bg-card grid gap-x-10 gap-y-6 rounded-md p-4 shadow-[0_1px_2px_rgb(0_0_0/0.12),0_6px_20px_-8px_rgb(0_0_0/0.25)] sm:p-7 md:grid-cols-[1.3fr_1fr_1fr]"
    >
      {findings.map(([figure, meaning], i) => (
        <div key={meaning} className="flex flex-col justify-end">
          <p
            className={cn(
              "figures font-bold tracking-tight",
              i ? "text-3xl" : "text-phosphor text-5xl sm:text-6xl",
            )}
          >
            {figure}
          </p>
          <p className="text-muted-foreground mt-2 max-w-sm leading-relaxed">{meaning}</p>
        </div>
      ))}
    </section>
  );
}

/** Error rates on one scale: told the truth, nothing, and something wrong. */
function Told({ rows }: { rows: BenchmarkRow[] }) {
  const most =
    Math.max(...rows.flatMap((r) => [r.test_true_cer.mean, r.test_swapped_cer.mean])) * 1.1;
  const marks = [
    ["test_true_cer", "The truth", "bg-phosphor"],
    ["test_unknown_cer", "Nothing", "bg-blank ring-1 ring-foreground/40"],
    ["test_swapped_cer", "Metadata of another image", "bg-airmail"],
  ] as const;
  return (
    <>
      <p className="mb-4 flex flex-wrap gap-x-5 gap-y-1">
        {marks.map(([key, label, look]) => (
          <span key={key} className="flex items-center gap-2">
            <span className={cn("h-2.5 w-5", look)} /> {label}
          </span>
        ))}
      </p>
      <div className="grid gap-5">
        {rows.map((r) => (
          <div key={r.config} className="figures grid gap-x-5 gap-y-1.5 sm:grid-cols-[13rem_1fr]">
            <h3 className="font-medium">{r.name}</h3>
            <div className="grid gap-1">
              {marks.map(([key, label, look]) => (
                <div key={key} className="flex items-center gap-2">
                  <span
                    className={cn("h-2.5", look)}
                    style={{ width: `${(85 * r[key].mean) / most}%` }}
                  />
                  <span className="text-xs">
                    <span className="sr-only">{label}: </span>
                    {percent(r[key].mean)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </>
  );
}

/** The same FiLM model trained once more with quality and language heads that see the metadata. */
function Leak({ benchmark }: { benchmark: Benchmark }) {
  const film = benchmark.configs.find((r) => r.config === "multi_input");
  const leak = benchmark.heads_see_metadata;
  if (!film?.test_quality || leak.test_quality === undefined) return null;
  return (
    <section className="bg-card grid min-w-0 items-center gap-x-12 gap-y-6 rounded-md p-4 sm:p-6 lg:grid-cols-2">
      <div>
        <h2 className="text-lg font-bold">A number that is too good</h2>
        <p className="text-muted-foreground mt-1 max-w-prose">
          The quality label is computed from blur, noise and rotation. When the quality head may
          read the metadata too, it copies the answer instead of looking at the image. That model is
          useless for an upload, where the metadata is unknown, so the included ones only see the
          image.
        </p>
      </div>
      <dl className="figures grid gap-4">
        {(
          [
            ["Head sees the image", film.test_quality.mean, "bg-foreground"],
            ["Head sees the metadata", leak.test_quality, "bg-phosphor"],
          ] as const
        ).map(([label, share, look]) => (
          <div key={label}>
            <div className="flex items-baseline justify-between gap-4">
              <dt className="font-medium">{label}</dt>
              <dd className="text-2xl font-bold">{percent(share)}</dd>
            </div>
            <div className="bg-muted mt-1.5 h-2.5" aria-hidden>
              <div className={cn("h-full", look)} style={{ width: percent(share) }} />
            </div>
          </div>
        ))}
        <p className="text-muted-foreground">Quality right on the test images. Chance is 33%.</p>
      </dl>
    </section>
  );
}

export default function ComparePage() {
  const benchmark = useApi<Benchmark>("/benchmark");
  const runs = useApi<Summary[]>("/runs");
  if (runs.error) return <Failed message={runs.error} onRetry={runs.reload} />;
  if (!runs.data || (!benchmark.data && !benchmark.error)) return <Loading what="results" />;
  const own = runs.data.filter((r) => !r.pretrained);
  const b = benchmark.data;
  const working = b?.configs.filter((r) => r.test_true_cer.mean < 0.5) ?? [];
  const best = Math.min(...working.map((r) => r.test_true_cer.mean));
  const decoders = b?.decoding.rows ?? [];
  const fewest = Math.min(...decoders.filter((d) => d.split === "test").map((d) => d.cer));
  return (
    <div className="grid gap-6">
      <PageTitle title="Does it help to know the damage?">
        Four ways to bring the metadata in and four ways to weigh the tasks, trained on the same
        images and measured on words that no model has seen.
      </PageTitle>
      {b ? (
        <>
          <Findings benchmark={b} working={working} />
          <section className="bg-card min-w-0 rounded-md p-4 sm:p-6">
            <h2 className="text-lg font-bold">All models, in %</h2>
            <p className="text-muted-foreground mt-1 mb-5 max-w-prose">
              Wrong characters on {count(b.images.test)} test images, and how often the rest is
              right. Mean and deviation of three trainings, GradNorm once. Grey models did not learn
              to read.
            </p>
            <div className="relative -mx-3 overflow-x-auto">
              <table className="w-full min-w-[52rem]">
                <thead>
                  <tr>
                    <th className={cn(TH, "text-left")}>Model</th>
                    <th className={cn(TH, "text-left")}>Weights of the tasks</th>
                    <th className={TH}>Wrong, known fonts</th>
                    <th className={TH}>Wrong, new fonts</th>
                    <th className={TH}>Lines without a mistake</th>
                    <th className={TH}>Quality right</th>
                    <th className={TH}>Language right</th>
                    <th className={TH}>Training</th>
                  </tr>
                </thead>
                <tbody>
                  {b.configs.map((r) => (
                    <tr
                      key={r.config}
                      className={cn(!working.includes(r) && "text-muted-foreground")}
                    >
                      <th scope="row" className={cn(TD, "text-left font-medium")}>
                        <Link
                          className="underline-offset-4 hover:underline"
                          href={`/runs/${r.run}`}
                        >
                          {FUSION[r.fusion]}
                        </Link>
                      </th>
                      <td className={cn(TD, "text-left")}>{LOSS[r.loss]}</td>
                      <td
                        className={cn(
                          TD,
                          "text-base font-medium",
                          r.test_true_cer.mean === best && "text-phosphor font-bold",
                        )}
                      >
                        {spread(r.test_true_cer, 2)}
                      </td>
                      <td className={TD}>{spread(r.new_fonts_true_cer, 2)}</td>
                      <td className={TD}>{spread(r.test_true_exact)}</td>
                      <td className={TD}>{spread(r.test_quality)}</td>
                      <td className={TD}>{spread(r.test_language)}</td>
                      <td className={TD}>{duration(r.seconds.mean)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <section className="bg-card min-w-0 rounded-md p-4 sm:p-6">
              <h2 className="text-lg font-bold">Does the metadata help?</h2>
              <p className="text-muted-foreground mt-1 mb-5">
                Wrong characters of the same models when they are told something else about the
                image.
              </p>
              <Told rows={working.filter((r) => r.fusion !== "none")} />
            </section>
            <section className="bg-card min-w-0 rounded-md p-4 sm:p-6">
              <h2 className="text-lg font-bold">Greedy or beam search?</h2>
              <p className="text-muted-foreground mt-1 mb-4">
                One model, {b.configs.find((r) => r.run === b.decoding.run)?.name}, read out in
                several ways. Wrong characters and words in %.
              </p>
              <div className="relative -mx-3 overflow-x-auto">
                <table className="w-full min-w-[26rem]">
                  <thead>
                    <tr>
                      <th className={cn(TH, "text-left")}>Decoder</th>
                      <th className={TH}>Characters</th>
                      <th className={TH}>Words</th>
                      <th className={TH}>New fonts</th>
                      <th className={TH}>Per line</th>
                    </tr>
                  </thead>
                  <tbody>
                    {decoders
                      .filter((d) => d.split === "test")
                      .map((d) => {
                        const other = decoders.find(
                          (o) =>
                            o.split === "new_fonts" &&
                            o.decoder === d.decoder &&
                            o.width === d.width,
                        );
                        return (
                          <tr key={`${d.decoder}${d.width}`}>
                            <th scope="row" className={cn(TD, "text-left font-medium")}>
                              {d.decoder === "greedy"
                                ? "Greedy"
                                : `Beam ${d.width}${d.decoder === "beam_lm" ? " + language model" : ""}`}
                            </th>
                            <td className={cn(TD, d.cer === fewest && "text-phosphor font-bold")}>
                              {(100 * d.cer).toFixed(2)}
                            </td>
                            <td className={TD}>{(100 * d.wer).toFixed(1)}</td>
                            <td className={TD}>{other ? (100 * other.cer).toFixed(2) : "-"}</td>
                            <td className={TD}>{d.milliseconds.toFixed(2)} ms</td>
                          </tr>
                        );
                      })}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
          <Leak benchmark={b} />
        </>
      ) : (
        <p className="bg-card rounded-md p-6">{benchmark.error}</p>
      )}

      <section className="bg-card min-w-0 rounded-md p-4 sm:p-6">
        <h2 className="text-lg font-bold">Own models</h2>
        {own.length ? (
          <ul className="mt-3">
            {own.map((r) => (
              <li key={r.id} className="border-t first:border-t-0">
                <Link
                  href={`/runs/${r.id}`}
                  className="figures hover:bg-muted -mx-2 flex min-h-11 flex-wrap items-center gap-x-5 rounded-sm px-2 py-2"
                >
                  <span className="font-medium">{r.config.name}</span>
                  <span className="text-muted-foreground">
                    {FUSION[r.config.fusion]}, {LOSS[r.config.loss].toLowerCase()},{" "}
                    {moment(r.created_at)}
                  </span>
                  <span className="ml-auto">{percent(r.test.true.cer)} wrong</span>
                </Link>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-muted-foreground mt-1">
            None yet.{" "}
            <Link
              className="text-foreground font-medium underline underline-offset-4"
              href="/train"
            >
              Train one
            </Link>
          </p>
        )}
      </section>
      {b && (
        <p className="text-muted-foreground">
          Measured on a CPU with {b.machine.split(", ").slice(-2).join(" and ")}, with PyTorch{" "}
          {b.torch.split("+")[0]}.
        </p>
      )}
    </div>
  );
}
