"use client";

import { useCallback, useEffect, useState } from "react";

import { api } from "@/lib/api";

interface Loaded<T> {
  path: string | null;
  data?: T;
  error?: string;
}

/** The data behind an address. `path` may be null while it is not known yet. */
export function useApi<T>(path: string | null) {
  const [loaded, setLoaded] = useState<Loaded<T>>({ path: null });
  const [round, setRound] = useState(0);
  useEffect(() => {
    if (!path) return;
    let alive = true;
    api<T>(path).then(
      (data) => alive && setLoaded({ path, data }),
      (error: Error) => alive && setLoaded({ path, error: error.message }),
    );
    return () => {
      alive = false;
    };
  }, [path, round]);
  // An answer for an earlier address is not shown under the new one.
  const current = loaded.path === path ? loaded : { path };
  const reload = useCallback(() => setRound((r) => r + 1), []);
  return { data: current.data, error: current.error, reload };
}
