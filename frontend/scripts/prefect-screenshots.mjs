// Screenshots of the Prefect UI (docs/orchestration.md): the list of flow runs, the
// demonstration run that failed, was retried and succeeded, and the deployments with their
// schedules, and the retries of one task (docs/screenshots/). Needs the `prefect` service and
// at least one run of each flow.
//   PREFECT=http://127.0.0.1:4200 node scripts/prefect-screenshots.mjs
import { mkdir } from "node:fs/promises";
import { join, resolve } from "node:path";
import { chromium } from "playwright";

const PREFECT = process.env.PREFECT ?? "http://127.0.0.1:4200";
const OUT = resolve(process.env.OUT ?? "../docs/screenshots");

// The most recent completed run of demo-retry-flow that needed more than one attempt.
async function retriedDemoRun() {
  const response = await fetch(`${PREFECT}/api/flow_runs/filter`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      flows: { name: { any_: ["demo-retry-flow"] } },
      flow_runs: { state: { type: { any_: ["COMPLETED"] } } },
      sort: "START_TIME_DESC",
      limit: 20,
    }),
  });
  if (!response.ok) throw new Error(`Prefect API: ${response.status}`);
  const run = (await response.json()).find((r) => r.run_count > 2) ?? null;
  if (!run) throw new Error("no completed demo-retry-flow run with a manual retry");
  return run.id;
}

// The community pop-up and the "V1 UI" banner of a fresh server cover the page.
async function dismissOverlays(page) {
  for (const button of [
    page.getByRole("button", { name: "Skip", exact: true }),
    page.getByRole("button", { name: "Dismiss", exact: true }),
  ]) {
    for (const one of await button.all()) {
      if (await one.isVisible()) await one.click().catch(() => {});
    }
  }
}

async function open(page, path, text, name, { fullPage = false } = {}) {
  await page.goto(`${PREFECT}${path}`);
  await page.getByText(text).first().waitFor({ timeout: 30_000 });
  await page.waitForTimeout(2500); // charts and the timeline are drawn after the first paint
  await dismissOverlays(page);
  await page.waitForTimeout(800);
  await page.screenshot({ path: join(OUT, name), type: "jpeg", quality: 82, fullPage });
  console.log(name);
}

// The task run of `flaky-service-call` that needed retries in that flow run.
async function retriedTaskRun(flowRunId) {
  const response = await fetch(`${PREFECT}/api/task_runs/filter`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ flow_runs: { id: { any_: [flowRunId] } }, limit: 50 }),
  });
  if (!response.ok) throw new Error(`Prefect API: ${response.status}`);
  const run = (await response.json()).find(
    (r) => r.name.startsWith("flaky-service-call") && r.run_count > 1,
  );
  if (!run) throw new Error("no flaky-service-call task run with retries");
  return run.id;
}

await mkdir(OUT, { recursive: true });
const browser = await chromium.launch();
// Tall enough for the eight runs of the demonstration, wide enough for the schedules column.
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
const demo = await retriedDemoRun();
await page.setViewportSize({ width: 1600, height: 1600 });
await open(page, "/runs", "drift-check", "42-prefect-runs.jpg");
await page.setViewportSize({ width: 1600, height: 1000 });
await open(page, `/runs/flow-run/${demo}`, "fragile-step", "43-prefect-retried-run.jpg");
await open(page, "/deployments", "weekly-data", "44-prefect-deployments.jpg");
await page.setViewportSize({ width: 1600, height: 1300 });
await open(page, `/runs/task-run/${await retriedTaskRun(demo)}`, "Retry", "45-prefect-task-retries.jpg");
await browser.close();
