import { expect, test } from "@playwright/test";
import type { Overview, Attention, Encoding, Token } from "../src/api";

// Exercise the real FastAPI server and the checked-in training evidence.
test("overview, metric curves and synchronized comparison", async ({
  page,
}) => {
  const data: Overview = await (await page.request.get("/api/overview")).json();
  const run = data.runs.find((r) => r.name === "smoke")!;
  await page.goto("/");
  await expect(
    page.getByText(run.inspection.parameters.toLocaleString("en-US"), {
      exact: true,
    }),
  ).toBeVisible();
  await expect(page.locator(".recharts-line-curve").first()).toBeVisible();
  await page
    .getByRole("link", { name: "Training Monitor", exact: true })
    .click();
  await expect(page.locator(".plot")).toHaveCount(6);
  await page.getByRole("link", { name: "Experiment Comparison" }).click();
  await expect(page.getByText("Configuration differences")).toBeVisible();
  await expect(page.locator(".plot")).toHaveCount(4);
  await expect(page.getByText("Ablation results")).toBeVisible();
});

test("UTF-8 trace and byte sequence match API", async ({ page }) => {
  await page.goto("/#tokenizer");
  const text = "Once upon a time 🌿";
  const listener = page.waitForResponse(
    (r) =>
      r.url().endsWith("/api/tokenize") &&
      r.request().postDataJSON().text === text,
  );
  await page.getByLabel("Source text").fill(text);
  const data: Encoding = await (await listener).json();
  await expect(page.locator(".tokens button")).toHaveCount(data.ids.length);
  await expect(page.locator("tbody tr")).toHaveCount(data.steps.length);
  await expect(page.getByText("Exact match")).toBeVisible();
  await page.locator(".tokens button").last().click();
  await expect(page.locator(".readout")).toContainText("ID " + data.ids.at(-1));
});

test("invalid dimensions are rejected, repaired configuration reaches explorer", async ({
  page,
}) => {
  await page.goto("/#laboratory");
  const heads = page.getByLabel("Query heads");
  await heads.fill("3");
  await page.getByRole("button", { name: "Validate and inspect" }).click();
  await expect(page.getByRole("alert")).toContainText("divide evenly");
  await heads.fill("4");
  await page.getByLabel("Layers", { exact: true }).fill("3");
  await page.getByRole("button", { name: "Validate and inspect" }).click();
  await page.getByRole("link", { name: "Explore architecture" }).click();
  await expect(page.getByText("Decoder block × 3")).toBeVisible();
  await expect(page.getByText("token.weight", { exact: true })).toBeVisible();
});

test("real attention updates and streamed token probabilities", async ({
  page,
}) => {
  await page.goto("/#attention");
  const response = page.waitForResponse(
    (r) =>
      r.url().endsWith("/api/attention") &&
      r.request().postDataJSON().head === 1,
  );
  await page
    .getByRole("combobox", { name: "Head", exact: true })
    .selectOption("1");
  const data: Attention = await (await response).json();
  await expect(page.locator(".matrix button")).toHaveCount(
    data.tokens.length ** 2,
  );
  await page.locator(".matrix button").last().click();
  await expect(page.locator(".matrix-summary strong")).toHaveText(
    (data.matrix.at(-1)!.at(-1)! * 100).toFixed(3) + "%",
  );
  await page.getByRole("link", { name: "Generation Playground" }).click();
  await page.getByLabel("New tokens").fill("5");
  const generated = page.waitForResponse((r) =>
    r.url().endsWith("/api/generate"),
  );
  await page.getByRole("button", { name: "Generate", exact: true }).click();
  const tokens: Token[] = (await (await generated).text())
    .trim()
    .split("\n")
    .map((line) => JSON.parse(line));
  await expect(page.locator(".tokens button")).toHaveCount(tokens.length);
  await expect(page.locator(".output")).toHaveText(
    "Once upon a time" + tokens.map((t) => t.text).join(""),
  );
  await page.locator(".tokens button").last().click();
  await expect(
    page.getByText("Token " + tokens.length + " · ID " + tokens.at(-1)!.id),
  ).toBeVisible();
});

test("mobile navigation and viewport fit", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 820 });
  await page.goto("/");
  await expect(page.getByText("Cross-entropy loss")).toBeVisible();
  await page.getByRole("button", { name: "Open navigation" }).click();
  await page.getByRole("link", { name: "Architecture Explorer" }).click();
  await expect(page.getByText("Decoder topology")).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(375);
});
