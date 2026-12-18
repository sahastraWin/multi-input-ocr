/** What the page is for, in one line and a sentence. */
export function PageTitle({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="max-w-2xl">
      <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">{title}</h1>
      <p className="text-muted-foreground mt-1.5 text-base leading-relaxed">{children}</p>
    </div>
  );
}
