// Screenshots of the monitoring stack (docs/monitoring.md): the "Tujya" dashboard of Grafana
// and the Alerts page of Prometheus (docs/screenshots/). Needs the `prometheus` and `grafana`
// services, some traffic (scans, chat questions) and, for a firing alert, the dark drift demo
// (`python -m src.data.drift_demo --api http://127.0.0.1:8000 --only dark`, 5 minutes before).
//   GRAFANA=http://127.0.0.1:3000 PROMETHEUS=http://127.0.0.1:9090 node scripts/monitoring-stack-screenshots.mjs
import { mkdir } from "node:fs/promises";
import { join, resolve } from "node:path";
import { chromium } from "playwright";

const GRAFANA = process.env.GRAFANA ?? "http://127.0.0.1:3000";
const PROMETHEUS = process.env.PROMETHEUS ?? "http://127.0.0.1:9090";
const OUT = resolve(process.env.OUT ?? "../docs/screenshots");

await mkdir(OUT, { recursive: true });
const browser = await chromium.launch();

// Grafana: anonymous viewer, kiosk mode (no side menu), tall enough for every row.
const grafana = await browser.newPage({ viewport: { width: 1600, height: 2650 } });
await grafana.goto(`${GRAFANA}/d/tujya?orgId=1&kiosk&from=now-45m&to=now`);
await grafana.getByText("Data drift of the scanned photos").first().waitFor({ timeout: 60_000 });
await grafana.waitForTimeout(6000); // panels query Prometheus after the first paint
await grafana.screenshot({ path: join(OUT, "46-grafana-dashboard.jpg"), type: "jpeg", quality: 82 });
console.log("46-grafana-dashboard.jpg");

// Prometheus: the Alerts page, the drift rule unfolded.
const prometheus = await browser.newPage({ viewport: { width: 1500, height: 1100 } });
await prometheus.goto(`${PROMETHEUS}/alerts`);
const rule = prometheus.getByText("DataDriftDetected").first();
await rule.waitFor({ timeout: 30_000 });
await rule.click();
await prometheus.waitForTimeout(1500);
await prometheus.screenshot({
  path: join(OUT, "47-prometheus-alerts.jpg"),
  type: "jpeg",
  quality: 85,
  fullPage: true,
});
console.log("47-prometheus-alerts.jpg");

await browser.close();
