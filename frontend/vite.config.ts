import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const host = process.env.VERCEL_PROJECT_PRODUCTION_URL || process.env.VERCEL_URL;
const origin = host ? new URL(`https://${host}`).origin : "";
const api = { "/api": "http://127.0.0.1:8000" };

export default defineConfig({
  plugins: [
    react(),
    {
      name: "creditlens-preview",
      apply: "build",
      buildStart() {
        // A stale portfolio would silently attach valid scores to the wrong rows.
        const sample = readFileSync(new URL("../examples/synthetic/predict.csv", import.meta.url));
        const saved = JSON.parse(
          readFileSync(new URL("./src/generated/portfolio.json", import.meta.url), "utf8"),
        );
        if (saved.sample_sha256 !== createHash("sha256").update(sample).digest("hex")) {
          this.error(
            "Sample inputs changed. Regenerate the demo with python -m scripts.build_demo.",
          );
        }
      },
      generateBundle() {
        this.emitFile({
          type: "asset",
          fileName: "assets/preview.png",
          source: readFileSync(new URL("../docs/images/simulator.png", import.meta.url)),
        });
      },
      transformIndexHtml() {
        return [
          { tag: "meta", attrs: { property: "og:image", content: `${origin}/assets/preview.png` } },
          {
            tag: "meta",
            attrs: {
              property: "og:image:alt",
              content: "CreditLens loan simulator with a fictional application",
            },
          },
        ];
      },
    },
  ],
  server: {
    fs: { allow: [".", "../examples/synthetic/predict.csv"] },
    proxy: api,
  },
  preview: { proxy: api },
});
