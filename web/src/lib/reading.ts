import type { Step } from "./types.ts";

export interface Piece {
  /** What was read. "" if a character was left out. */
  read: string;
  /** What is printed. "" if the model made a character up. */
  truth: string;
}

/** Puts what was read next to what is printed, with as few differences as possible. */
export function align(read: string, truth: string): Piece[] {
  // Array.from, so that a character outside the basic plane counts once.
  const [a, b] = [Array.from(read), Array.from(truth)];
  const cost = a.map(() => [] as number[]).concat([[]]);
  for (let i = 0; i <= a.length; i++)
    for (let j = 0; j <= b.length; j++)
      cost[i][j] =
        i && j
          ? Math.min(
              cost[i - 1][j] + 1,
              cost[i][j - 1] + 1,
              cost[i - 1][j - 1] + Number(a[i - 1] !== b[j - 1]),
            )
          : i + j;
  const pieces: Piece[] = [];
  let [i, j] = [a.length, b.length];
  while (i || j) {
    if (i && j && cost[i][j] === cost[i - 1][j - 1] + Number(a[i - 1] !== b[j - 1]))
      pieces.push({ read: a[--i], truth: b[--j] });
    else if (j && cost[i][j] === cost[i][j - 1] + 1) pieces.push({ read: "", truth: b[--j] });
    else pieces.push({ read: a[--i], truth: "" });
  }
  return pieces.reverse();
}

/** The steps at which a new character begins. The steps after it only repeat it. */
export const begins = (steps: Pick<Step, "character">[]): boolean[] =>
  steps.map((s, i) => s.character !== "" && s.character !== steps[i - 1]?.character);
