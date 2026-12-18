"use client";

import { Code, SunMoon } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "next-themes";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const PAGES = [
  ["/", "Read"],
  ["/compare", "Compare"],
  ["/train", "Train"],
] as const;

const SOURCE = "https://github.com/sahastraWin/multi-input-ocr";

/** The page of a single model belongs to Compare. */
const isOpen = (href: string, path: string) =>
  path === href || (href === "/compare" && path.startsWith("/runs/"));

export function SiteHeader() {
  const path = usePathname();
  const { resolvedTheme, setTheme } = useTheme();
  return (
    <header className="bg-card border-b">
      <div className="mx-auto flex max-w-7xl items-center gap-x-2 sm:gap-x-6 px-4 sm:px-6">
        <Link
          href="/"
          className="focus-visible:ring-ring/50 hidden h-12 items-center gap-2.5 rounded-sm text-base font-bold tracking-tight outline-none focus-visible:ring-3 sm:flex"
        >
          <span className="flex h-4 items-end gap-0.5" aria-hidden>
            <span className="bg-phosphor h-full w-1" />
            <span className="bg-blank h-1.5 w-1" />
            <span className="bg-phosphor h-3 w-1" />
            <span className="bg-phosphor h-full w-1" />
          </span>
          multi-input-ocr
        </Link>
        <nav className="flex" aria-label="Pages">
          {PAGES.map(([href, label]) => (
            <Link
              key={href}
              href={href}
              aria-current={isOpen(href, path) ? "page" : undefined}
              className={cn(
                "focus-visible:ring-ring/50 flex h-11 shrink-0 items-center border-b-2 border-transparent px-2.5 font-medium sm:px-3 outline-none focus-visible:ring-3 sm:h-12",
                isOpen(href, path)
                  ? "border-phosphor"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              {label}
            </Link>
          ))}
        </nav>
        <a
          href={SOURCE}
          target="_blank"
          rel="noreferrer"
          className="text-muted-foreground hover:text-foreground focus-visible:ring-ring/50 ml-auto flex h-10 items-center gap-1.5 rounded-sm px-2 font-medium outline-none focus-visible:ring-3"
        >
          <Code className="size-4" aria-hidden /> Source
        </a>
        <Button
          variant="ghost"
          className="size-10"
          aria-label="Switch between light and dark"
          onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
        >
          <SunMoon />
        </Button>
      </div>
    </header>
  );
}
