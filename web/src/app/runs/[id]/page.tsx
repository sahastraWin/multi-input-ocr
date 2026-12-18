"use client";

import { ChevronLeft } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { toast } from "sonner";

import { LossChart } from "@/components/loss-chart";
import { Failed, Loading } from "@/components/states";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { useApi } from "@/components/use-api";
import { api } from "@/lib/api";
import { count, duration, FUSION, LOSS, percent } from "@/lib/format";
import type { Run, Summary } from "@/lib/types";

const shown = (c: string) => (c === " " ? "␣" : c);

export default function RunPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const run = useApi<Run>(`/runs/${encodeURIComponent(id)}`);
  const runs = useApi<Summary[]>("/runs");
  if (run.error)
    return run.error.startsWith("There is no run") ? (
      <div className="py-24 text-center">
        <p>This model does not exist any more.</p>
        <Link
          href="/compare"
          className="mt-2 inline-block font-medium underline underline-offset-4"
        >
          See all models
        </Link>
      </div>
    ) : (
      <Failed message={run.error} onRetry={run.reload} />
    );
  if (!run.data || !runs.data) return <Loading what="the model" />;
  const r = run.data;
  const { config, test } = r;
  const own = !runs.data.find((s) => s.id === id)?.pretrained;
  const damages = [...new Set(r.by_damage.map((g) => g.damage))];
  const worst = Math.max(...r.by_damage.map((g) => g.cer), 0.001);
  const figures: [string, string][] = [
    [percent(r.new_fonts.true.cer), "with new fonts"],
    [percent(test.true.exact, 0), "of the lines without a mistake"],
    ...(test.quality_accuracy !== null && test.language_accuracy !== null
      ? ([
          [percent(test.quality_accuracy, 0), "quality right"],
          [percent(test.language_accuracy, 0), "language right"],
        ] as [string, string][])
      : []),
  ];
  const facts: [string, string][] = [
    ["Metadata", FUSION[config.fusion]],
    ["Weights of the tasks", LOSS[config.loss]],
    ["Size", `${config.width} of the full width, ${count(r.parameters)} parameters`],
    ["Training images", count(r.training_images)],
    [
      "Best epoch",
      `${r.best_epoch} of ${r.epochs.length}${r.cancelled ? ", stopped by hand" : ""}`,
    ],
    ["Time", duration(r.seconds)],
    ["Highest learning rate", String(config.learning_rate)],
    ["Seed", String(config.seed)],
  ];
  const remove = async () => {
    try {
      await api(`/runs/${id}`, undefined, "DELETE");
      toast.success("Deleted");
      router.push("/compare");
    } catch (error) {
      toast.error((error as Error).message);
    }
  };
  return (
    <div className="grid grid-cols-1 gap-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <Link
            href="/compare"
            className="text-muted-foreground hover:text-foreground inline-flex min-h-8 items-center gap-1 font-medium"
          >
            <ChevronLeft className="size-4" aria-hidden /> All models
          </Link>
          <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">{config.name}</h1>
        </div>
        <div className="flex gap-2">
          <Button className="h-10 px-4" nativeButton={false} render={<Link href={`/?run=${id}`} />}>
            Read with it
          </Button>
          {own && (
            <AlertDialog>
              <AlertDialogTrigger render={<Button variant="outline" className="h-10 px-4" />}>
                Delete
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>Delete this model?</AlertDialogTitle>
                  <AlertDialogDescription>
                    The model and its measurements are removed for good.
                  </AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel>Keep it</AlertDialogCancel>
                  <AlertDialogAction variant="destructive" onClick={() => void remove()}>
                    Delete
                  </AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
          )}
        </div>
      </div>
      {r.warning && (
        <p className="bg-card text-destructive rounded-md px-4 py-3 font-medium" role="alert">
          {r.warning}
        </p>
      )}
      <section className="bg-card rounded-md p-4 sm:p-6">
        <dl className="figures mb-8 flex flex-wrap items-end gap-x-9 gap-y-4">
          <div>
            <dd className="text-5xl font-bold tracking-tight">{percent(test.true.cer)}</dd>
            <dt className="text-muted-foreground mt-1">
              of the characters in test images are wrong
            </dt>
          </div>
          {figures.map(([value, name]) => (
            <div key={name}>
              <dd className="text-xl font-bold">{value}</dd>
              <dt className="text-muted-foreground mt-1">{name}</dt>
            </div>
          ))}
        </dl>
        <LossChart config={config} epochs={r.epochs} />
      </section>
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section className="bg-card rounded-md p-4 sm:p-6">
          <h2 className="text-lg font-bold">What makes reading hard</h2>
          <p className="text-muted-foreground mt-1 mb-4">
            Wrong characters in groups of test images. Every image has several kinds of damage.
          </p>
          <div className="figures grid gap-4">
            {damages.map((damage) => (
              <div key={damage} className="grid gap-1 sm:grid-cols-[7rem_1fr]">
                <h3 className="font-medium first-letter:uppercase">{damage}</h3>
                <dl className="grid gap-1">
                  {r.by_damage
                    .filter((g) => g.damage === damage)
                    .map((g) => (
                      <div
                        key={g.group}
                        className="grid grid-cols-[4.5rem_1fr_3rem] items-center gap-2"
                      >
                        <dt className="text-muted-foreground">{g.group}</dt>
                        <dd aria-hidden>
                          <span
                            className="bg-phosphor block h-2.5"
                            style={{ width: `${(100 * g.cer) / worst}%` }}
                          />
                        </dd>
                        <dd className="text-right">{percent(g.cer)}</dd>
                      </div>
                    ))}
                </dl>
              </div>
            ))}
          </div>
        </section>
        <div className="grid content-start gap-5">
          <section className="bg-card rounded-md p-4 sm:p-6">
            <h2 className="text-lg font-bold">Most frequent mistakes</h2>
            {r.confusions.length ? (
              <ul className="font-print mt-4 grid grid-cols-2 gap-x-8 gap-y-1.5 sm:grid-cols-3">
                {r.confusions.map((c) => (
                  <li key={`${c.truth}>${c.read}`} className="flex items-baseline gap-2">
                    <span className="text-lg">{shown(c.truth) || "–"}</span>
                    <span className="text-muted-foreground" aria-label="read as">
                      →
                    </span>
                    <span className="bg-smudge px-1 text-lg">{shown(c.read) || "–"}</span>
                    <span className="text-muted-foreground ml-auto">{c.times}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-muted-foreground mt-1">None.</p>
            )}
            <p className="text-muted-foreground mt-4">
              Printed, read as, how often. A dash stands for no character.
            </p>
          </section>
          <section className="bg-card rounded-md p-4 sm:p-6">
            <h2 className="mb-2 text-lg font-bold">Settings</h2>
            <dl className="figures">
              {facts.map(([name, value]) => (
                <div
                  key={name}
                  className="flex justify-between gap-4 border-b py-2 last:border-b-0"
                >
                  <dt className="text-muted-foreground">{name}</dt>
                  <dd className="text-right">{value}</dd>
                </div>
              ))}
            </dl>
          </section>
        </div>
      </div>
    </div>
  );
}
