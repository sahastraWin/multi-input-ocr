import type { Config, Epoch } from "@/lib/types";
import { cn } from "@/lib/utils";

import { LineChart } from "./charts";

const TASKS = [
  ["Text", "var(--phosphor)"],
  ["Quality", "var(--airmail)"],
  ["Language", "var(--faded)"],
] as const;

/** The error rate on new images. With several tasks also their weights and their losses. */
export function LossChart({ config, epochs }: { config: Config; epochs: Epoch[] }) {
  const range: [number, number] = [1, Math.max(config.epochs, 2)];
  const tasks = TASKS.slice(0, epochs[0]?.losses.length ?? 0);
  const lines = (pick: (e: Epoch) => number[]) =>
    tasks.map(([name, color], i) => ({
      name,
      color,
      dashed: i === 2,
      points: epochs.map((e): [number, number] => [e.epoch, pick(e)[i]]),
    }));
  return (
    <div
      className={cn(
        "grid grid-cols-1 gap-8",
        tasks.length > 1 ? "md:grid-cols-2 xl:grid-cols-3" : "lg:grid-cols-2",
      )}
    >
      <LineChart
        x="Epoch"
        y="Wrong characters in new images, %"
        range={range}
        lines={[
          {
            name: "Wrong characters",
            color: "var(--phosphor)",
            points: epochs.map((e) => [e.epoch, 100 * e.val_cer]),
          },
        ]}
      />
      {tasks.length > 1 ? (
        <LineChart
          x="Epoch"
          y="Weight of each task in the loss"
          range={range}
          lines={lines((e) => e.weights)}
        />
      ) : (
        <LineChart
          x="Epoch"
          y="Loss per character in training"
          range={range}
          lines={lines((e) => e.losses)}
        />
      )}
      {tasks.length > 1 && (
        <LineChart
          x="Epoch"
          y="Loss in training. Guessing gives 1.10 for quality and 1.39 for language"
          range={range}
          lines={lines((e) => e.losses.map((v) => Math.min(v, 3)))}
        />
      )}
    </div>
  );
}
