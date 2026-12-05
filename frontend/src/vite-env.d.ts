/// <reference types="vite/client" />

declare module "plotly.js-dist-min" {
  import type { Config, Data, Layout } from "plotly.js";
  const Plotly: {
    react: (
      root: HTMLElement,
      data: Data[],
      layout?: Partial<Layout>,
      config?: Partial<Config>
    ) => Promise<HTMLElement>;
    Plots: {
      resize: (root: HTMLElement) => void;
    };
  };
  export default Plotly;
}
