import { cloudflareTest } from "@cloudflare/vitest-plugin";
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    passWithNoTests: true,
    projects: [
      {
        test: {
          name: "unit",
          environment: "node",
          include: ["tests/harness.test.ts", "tests/loop.test.ts"],
        },
      },
      {
        plugins: [
          cloudflareTest({
            wrangler: {
              configPath: "./wrangler.jsonc",
            },
            miniflare: {
              bindings: {
                GEMINI_API_KEY: "test-gemini-api-key",
              },
            },
          }),
        ],
        test: {
          name: "workers",
          include: ["tests/workers-integration.test.ts"],
        },
      },
    ],
  },
});
