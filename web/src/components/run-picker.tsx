import { moment } from "@/lib/format";
import type { Summary } from "@/lib/types";

/** A native select, so that it works with any keyboard or phone. */
export function RunPicker({
  runs,
  value,
  onChange,
}: {
  runs: Summary[];
  value: string;
  onChange: (id: string) => void;
}) {
  const groups = [
    ["Own", runs.filter((r) => !r.pretrained)],
    ["Included", runs.filter((r) => r.pretrained)],
  ] as const;
  return (
    <label className="flex w-full items-center gap-3 sm:w-auto">
      <span className="text-muted-foreground">Model</span>
      <select
        className="field min-w-0 font-medium sm:w-auto"
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {groups.map(
          ([name, group]) =>
            group.length > 0 && (
              <optgroup key={name} label={name}>
                {group.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.config.name}
                    {!r.pretrained && `, ${moment(r.created_at)}`}
                  </option>
                ))}
              </optgroup>
            ),
        )}
      </select>
    </label>
  );
}
