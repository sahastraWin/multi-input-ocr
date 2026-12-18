import { Button } from "@/components/ui/button";

const BARS = [100, 33, 100, 33, 80, 100, 33, 33, 100, 60, 33, 100];

export function Loading({ what }: { what: string }) {
  return (
    <div className="py-24 text-center" role="status">
      <div className="mx-auto flex h-10 w-32 animate-pulse items-end gap-1" aria-hidden>
        {BARS.map((height, i) => (
          <span
            key={i}
            className={height === 33 ? "bg-foreground/20 flex-1" : "bg-phosphor flex-1"}
            style={{ height: `${height}%` }}
          />
        ))}
      </div>
      <p className="text-muted-foreground mt-4">Loading {what}</p>
    </div>
  );
}

export function Failed({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div className="bg-card mx-auto my-16 max-w-md rounded-md p-8 text-center" role="alert">
      <p className="text-destructive text-base font-medium">{message}</p>
      <p className="text-muted-foreground mt-2">
        Start it with{" "}
        <code className="bg-muted font-print text-foreground rounded-sm px-1.5 py-0.5">
          python main.py serve
        </code>
      </p>
      <Button className="mt-5 h-10 px-4" onClick={onRetry}>
        Try again
      </Button>
    </div>
  );
}
