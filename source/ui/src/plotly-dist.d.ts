declare module 'plotly.js-dist-min' {
  interface PlotlyApi {
    newPlot(
      el: HTMLElement,
      data: unknown[],
      layout?: unknown,
      config?: unknown,
    ): Promise<HTMLElement>
    react(
      el: HTMLElement,
      data: unknown[],
      layout?: unknown,
      config?: unknown,
    ): Promise<HTMLElement>
    purge(el: HTMLElement): void
  }
  const Plotly: PlotlyApi
  export default Plotly
}
