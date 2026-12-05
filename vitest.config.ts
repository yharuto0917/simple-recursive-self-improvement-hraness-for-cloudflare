import { cloudflareTest } from "@cloudflare/vitest-plugin";
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    passWithNoTests: true,
    // Workers integration tests share a single HARNESS_WORKFLOW introspection session and globalThis.fetch spy.
    fileParallelism: false,
    projects: [
      {
        test: {
          name: "unit",
          environment: "node",
          include: [
            "tests/harness.test.ts",
            "tests/loop.test.ts",
            "tests/workflow-logic.test.ts",
            "tests/sandbox.test.ts",
            "tests/tools/**/*.test.ts",
          ],
          server: {
            deps: {
              inline: ["@cloudflare/sandbox"],
            },
          },
        },
      },
      {
        plugins: [
          cloudflareTest({
            wrangler: {
              configPath: "./wrangler.test.jsonc",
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
          include: ["tests/workers-integration.test.ts", "tests/workers-workflow-e2e.test.ts"],
        },
      },
    ],
  },
});
