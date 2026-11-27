import type { EChartsOption } from "echarts";
import type { ChartTheme } from "./theme";

type Lib = typeof import("./echarts");
let loading: Promise<Lib> | null = null;

/** Load ECharts once, on the first chart; cards and tables do not wait for it. */
export function loadECharts(): Promise<Lib> {
  loading ??= import("./echarts");
  return loading;
}

/** Pure option builder shared by on-screen charts and light-theme exports. */
export type Build<D> = (data: D, theme: ChartTheme) => EChartsOption;
