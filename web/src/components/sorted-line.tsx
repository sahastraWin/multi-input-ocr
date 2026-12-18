"use client";

import { useState } from "react";

import { percent } from "@/lib/format";
import { begins } from "@/lib/reading";
import type { Step } from "@/lib/types";
import { cn } from "@/lib/utils";

const named = (c: string) => (c === "" ? "blank" : c === " " ? "space" : c);

/**
 * The line as the model gets it, and under it one bar for each of the 64 steps. A bar is as high
 * as the model is sure. Red bars read a character, and grey ones are blanks.
 */
export function SortedLine({
  image,
  alt,
  steps,
  attention,
}: {
  image: string;
  alt: string;
  steps: Step[];
  attention: number[] | null;
}) {
  const [at, setAt] = useState<number | null>(null);
  const first = begins(steps);
  const most = attention ? Math.max(...attention) : 1;
  const chosen = at === null ? null : steps[at];
  const move = (event: React.PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const step = Math.floor(((event.clientX - box.left) / box.width) * steps.length);
    setAt(Math.max(0, Math.min(steps.length - 1, step)));
  };
  return (
    <div>
      <div
        className="focus-visible:ring-ring/60 relative touch-pan-y rounded-sm outline-none focus-visible:ring-3"
        tabIndex={0}
        role="group"
        aria-label="The 64 steps. Use the left and right arrow keys to go through them."
        onPointerMove={move}
        onPointerDown={move}
        onPointerLeave={() => setAt(null)}
        onBlur={() => setAt(null)}
        onKeyDown={(event) => {
          const by = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
          if (!by) return;
          event.preventDefault();
          setAt((now) => Math.max(0, Math.min(steps.length - 1, (now ?? -by) + by)));
        }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element -- a data URL has nothing to optimise */}
        <img
          src={image}
          alt={alt}
          width={256}
          height={32}
          className="block aspect-8/1 w-full rounded-xs [image-rendering:pixelated]"
        />
        <div className="font-print mt-2 grid h-5 grid-cols-[repeat(64,minmax(0,1fr))]" aria-hidden>
          {steps.map((s, i) => (
            <span
              key={i}
              className="flex justify-center text-[11px] leading-5 font-medium whitespace-pre sm:text-base"
            >
              {first[i] && (s.character === " " ? "␣" : s.character)}
            </span>
          ))}
        </div>
        <div
          className="grid h-16 grid-cols-[repeat(64,minmax(0,1fr))] items-end gap-px sm:h-24 sm:gap-[3px]"
          aria-hidden
        >
          {steps.map((s, i) => (
            <span
              key={i}
              className={cn(
                "transition-[height] duration-150",
                s.character ? "bg-phosphor" : "bg-blank",
              )}
              // Blanks are cut to a third, so that the characters stand out.
              style={{ height: `${s.probability * (s.character ? 100 : 33)}%` }}
            />
          ))}
        </div>
        {attention && (
          <div
            className="mt-1.5 grid h-8 grid-cols-[repeat(64,minmax(0,1fr))] items-start gap-px sm:gap-[3px]"
            aria-hidden
          >
            {attention.map((v, i) => (
              <span key={i} className="bg-airmail" style={{ height: `${(100 * v) / most}%` }} />
            ))}
          </div>
        )}
        {at !== null && (
          <span
            aria-hidden
            className="border-ink pointer-events-none absolute inset-y-0 border-x border-current"
            style={{ left: `${(100 * at) / steps.length}%`, width: `${100 / steps.length}%` }}
          />
        )}
      </div>
      <p className="text-muted-foreground figures mt-2 min-h-10 sm:min-h-5" aria-live="polite">
        {chosen ? (
          <>
            Step {at! + 1}:{" "}
            <span className="text-foreground font-medium">{named(chosen.character)}</span>{" "}
            {percent(chosen.probability)}, then {named(chosen.second)}{" "}
            {percent(chosen.second_probability)}
            {attention && `, attention ${percent(attention[at!])}`}
          </>
        ) : (
          <>
            64 steps from left to right. Red reads a character, grey is a blank.
            {attention && " Blue is where the metadata looks."}
          </>
        )}
      </p>
    </div>
  );
}
