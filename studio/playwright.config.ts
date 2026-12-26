import { defineConfig } from "@playwright/test";
const baseURL = process.env.STUDIO_URL ?? "http://127.0.0.1:8787";
export default defineConfig({
  testDir: "tests",
  timeout: 30000,
  workers: 1,
  use: {
    baseURL,
    launchOptions: { executablePath: process.env.CHROMIUM_PATH },
    viewport: { width: 1366, height: 820 },
  },
  webServer: process.env.STUDIO_URL
    ? undefined
    : {
        cwd: "..",
        command: "uv run --locked neurocore serve --port 8787",
        url: baseURL,
        reuseExistingServer: true,
        timeout: 90000,
      },
});
