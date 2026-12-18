"use client";

import { useEffect, useState } from "react";

import { api } from "@/lib/api";

/** Sends `body` whenever it changes, shortly after the last change. The old answer stays meanwhile. */
export function useAnswer<T>(path: string, body: unknown | null) {
  const [answer, setAnswer] = useState<{ data?: T; error?: string }>({});
  const text = body === null ? null : JSON.stringify(body);
  useEffect(() => {
    if (!text) return;
    let alive = true;
    const timer = setTimeout(() => {
      api<T>(path, JSON.parse(text)).then(
        (data) => alive && setAnswer({ data }),
        (error: Error) => alive && setAnswer((old) => ({ data: old.data, error: error.message })),
      );
    }, 60);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [path, text]);
  return answer;
}
