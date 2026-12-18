import { ticks } from "@/lib/format";

export interface Line {
  name: string;
  points: [number, number][];
  color: string;
  dashed?: boolean;
  dots?: boolean;
}

const W = 560;
const PAD = { left: 44, right: 12, top: 10, bottom: 40 };

/** A line chart with a legend in words. The same numbers are in a table for screen readers. */
export function LineChart({
  lines,
  x,
  y,
  height = 260,
  range,
  labels,
}: {
  lines: Line[];
  x: string;
  y: string;
  height?: number;
  range?: [number, number];
  /** Text next to single points of the first line. */
  labels?: string[];
}) {
  const all = lines.flatMap((l) => l.points);
  if (!all.length) return null;
  const xs = all.map((p) => p[0]);
  const ys = all.map((p) => p[1]);
  const [x0, x1] = range ?? [Math.min(...xs), Math.max(...xs)];
  const spread = Math.max(...ys) - Math.min(...ys) || 1;
  const [y0, y1] = [Math.max(0, Math.min(...ys) - spread * 0.08), Math.max(...ys) + spread * 0.08];
  const px = (v: number) => PAD.left + ((v - x0) / (x1 - x0 || 1)) * (W - PAD.left - PAD.right);
  const py = (v: number) => PAD.top + (1 - (v - y0) / (y1 - y0)) * (height - PAD.top - PAD.bottom);
  return (
    <figure className="relative min-w-0">
      <svg viewBox={`0 0 ${W} ${height}`} className="figures w-full" aria-hidden>
        {ticks(y0, y1, 4).map((t) => (
          <g key={t}>
            <line x1={PAD.left} x2={W - PAD.right} y1={py(t)} y2={py(t)} stroke="var(--border)" />
            <text
              x={PAD.left - 8}
              y={py(t) + 4}
              textAnchor="end"
              className="fill-muted-foreground text-[13px]"
            >
              {t}
            </text>
          </g>
        ))}
        {ticks(x0, x1, 5).map((t) => (
          <text
            key={t}
            x={px(t)}
            y={height - 22}
            textAnchor="middle"
            className="fill-muted-foreground text-[13px]"
          >
            {t}
          </text>
        ))}
        <text
          x={(PAD.left + W) / 2}
          y={height - 3}
          textAnchor="middle"
          className="fill-muted-foreground text-[13px]"
        >
          {x}
        </text>
        {lines.map((l) => (
          <g key={l.name}>
            <polyline
              points={l.points.map(([a, b]) => `${px(a)},${py(b)}`).join(" ")}
              fill="none"
              stroke={l.color}
              strokeWidth={2.25}
              strokeLinejoin="round"
              strokeDasharray={l.dashed ? "6 5" : undefined}
            />
            {l.dots &&
              l.points.map(([a, b]) => (
                <circle
                  key={a}
                  cx={px(a)}
                  cy={py(b)}
                  r={4}
                  fill={l.color}
                  stroke="var(--card)"
                  strokeWidth={1.5}
                />
              ))}
          </g>
        ))}
        {labels?.map((text, i) => {
          const [a, b] = lines[0].points[i];
          return (
            <text
              key={text}
              x={px(a) + 9}
              y={py(b) + 16}
              className="fill-foreground text-[13px] font-medium"
            >
              {text}
            </text>
          );
        })}
      </svg>
      <figcaption className="mt-2 flex flex-wrap gap-x-5 gap-y-1">
        {lines.length > 1 &&
          lines.map((l) => (
            <span key={l.name} className="flex items-center gap-2">
              <svg width="22" height="8" aria-hidden>
                <line
                  x1="0"
                  x2="22"
                  y1="4"
                  y2="4"
                  stroke={l.color}
                  strokeWidth="2.5"
                  strokeDasharray={l.dashed ? "5 4" : undefined}
                />
              </svg>
              {l.name}
            </span>
          ))}
        <span className="text-muted-foreground">{y}</span>
      </figcaption>
      <div className="sr-only">
        <table>
          <caption>{y}</caption>
          <tbody>
            {lines.map((l) => (
              <tr key={l.name}>
                <th scope="row">{l.name}</th>
                {l.points.map(([a, b]) => (
                  <td key={a}>
                    {x} {a}: {b.toFixed(2)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </figure>
  );
}
