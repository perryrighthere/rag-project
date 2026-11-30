import { useEffect } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { API, api, active, type Run, type RunEvent } from "./api";

// SSE carries progress; polling also recovers from proxies that buffer or disable streams.
export function useLiveRun(id: string) {
  const client = useQueryClient();
  const query = useQuery({
    queryKey: ["run", id],
    queryFn: () => api<Run>(`/runs/${id}`),
    enabled: !!id,
    refetchInterval: (q) =>
      !q.state.data || active(q.state.data.status) ? 1500 : false,
  });
  const live = !!id && (!query.data || active(query.data.status));
  useEffect(() => {
    if (!live) return;
    const current = client.getQueryData<Run>(["run", id]);
    const after = current?.events?.at(-1)?.sequence || 0;
    const stream = new EventSource(`${API}/runs/${id}/events?after=${after}`);
    stream.addEventListener("progress", (message) => {
      const data = JSON.parse((message as MessageEvent).data) as {
        events: RunEvent[];
        status: string;
      };
      client.setQueryData<Run>(["run", id], (old) => {
        if (!old || !active(old.status)) return old;
        const events = new Map(old.events.map((e, i) => [e.sequence ?? -i, e]));
        data.events.forEach((e) => events.set(e.sequence!, e));
        return {
          ...old,
          events: [...events.values()]
            .sort((a, b) => (a.sequence || 0) - (b.sequence || 0))
            .slice(-512),
        };
      });
    });
    stream.addEventListener("result", (message) => {
      client.setQueryData(
        ["run", id],
        JSON.parse((message as MessageEvent).data),
      );
      stream.close();
    });
    stream.addEventListener("removed", () => {
      stream.close();
      void client.invalidateQueries({ queryKey: ["run", id] });
    });
    stream.onerror = () => stream.close(); // polling remains available, including on old servers
    return () => stream.close();
  }, [id, live, client]);
  return query;
}
