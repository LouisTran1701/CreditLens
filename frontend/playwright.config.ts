import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "tests",
  timeout: 30000,
  workers: 2,
  use: { baseURL: process.env.PLAYWRIGHT_BASE_URL || "http://127.0.0.1:8000", channel: "chrome" },
  projects: [
    { name: "desktop", use: { viewport: { width: 1360, height: 960 } } },
    {
      name: "mobile",
      use: {
        viewport: { width: 320, height: 720 },
        hasTouch: true,
        isMobile: true,
        reducedMotion: "reduce",
      },
    },
  ],
});
