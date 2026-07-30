import fs from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");
const datasetPath = path.join(root, "Backend", "evaluation", "incidents.json");
const outputPath = path.join(root, "Backend", "evaluation", "latest-results.json");
const apiBase = process.env.RESCUER_API_URL || "http://127.0.0.1:8000";
const limit = Number(process.env.EVAL_LIMIT || 0);

// A neutral 1x1 PNG with no EXIF, GPS, text, landmark, or scene content.
const blankImage =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M/wHwAF/gL+X1WQ0gAAAABJRU5ErkJggg==";

const dataset = JSON.parse(await fs.readFile(datasetPath, "utf8"));
const selected = limit > 0 ? dataset.cases.slice(0, limit) : dataset.cases;
const results = [];

for (const testCase of selected) {
  const imageCase = testCase.input_type === "blank_image";
  const response = await fetch(`${apiBase}/api/evaluation/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      report: testCase.report,
      photo_data_url: imageCase ? blankImage : null,
      source: {
        channel: "CONTROL_ROOM",
        reporter_role: "DISPATCHER",
        location_method: "LANDMARK_TEXT",
        latitude: null,
        longitude: null,
        reporter_verified: true,
      },
    }),
  });

  if (!response.ok) {
    const body = await response.text();
    results.push({
      id: testCase.id,
      completed: false,
      error: `${response.status}: ${body.slice(0, 300)}`,
    });
    console.error(`FAIL ${testCase.id}: live API returned ${response.status}`);
    continue;
  }

  const actual = await response.json();
  if (actual.model_mode !== "hugging_face") {
    throw new Error(`${testCase.id} returned a non-live result; benchmark aborted.`);
  }
  const predicted = {
    hazard_type: actual.extraction.hazard_type,
    district: actual.extraction.district,
    obstruction: actual.extraction.obstruction,
    should_resolve_location: actual.resolved_location.status === "RESOLVED",
  };
  const checks = {
    hazard: predicted.hazard_type === testCase.expected.hazard_type,
    district:
      predicted.district.toLocaleLowerCase() ===
      testCase.expected.district.toLocaleLowerCase(),
    obstruction: predicted.obstruction === testCase.expected.obstruction,
    location:
      predicted.should_resolve_location ===
      testCase.expected.should_resolve_location,
  };
  results.push({
    id: testCase.id,
    completed: true,
    language: testCase.language,
    input_type: testCase.input_type,
    expected: testCase.expected,
    predicted,
    checks,
  });
  console.log(
    `${Object.values(checks).every(Boolean) ? "PASS" : "MISS"} ${testCase.id}`,
  );
}

const completed = results.filter((result) => result.completed);
const errors = results.filter((result) => !result.completed);
const accuracy = (key) =>
  completed.length
    ? Number(
        (
          completed.filter((result) => result.checks[key]).length /
          completed.length
        ).toFixed(4),
      )
    : null;
const refusalCases = completed.filter(
  (result) => result.expected.should_resolve_location === false,
);
const refusalCorrect = refusalCases.filter(
  (result) => result.predicted.should_resolve_location === false,
).length;

const report = {
  dataset_name: dataset.dataset_name,
  dataset_type: dataset.dataset_type,
  generated_at: new Date().toISOString(),
  api_base: apiBase,
  live_only: true,
  run_valid: errors.length === 0 && completed.length === selected.length,
  requested_cases: selected.length,
  completed_cases: completed.length,
  failed_requests: errors.length,
  metrics: {
    hazard_accuracy: accuracy("hazard"),
    district_accuracy: accuracy("district"),
    obstruction_accuracy: accuracy("obstruction"),
    location_decision_accuracy: accuracy("location"),
    refusal_recall:
      refusalCases.length
        ? Number((refusalCorrect / refusalCases.length).toFixed(4))
        : null,
  },
  note:
    "Scores are exact-match results from this live run. Synthetic prompts are not evidence of field effectiveness.",
  results,
};

await fs.writeFile(outputPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");
console.log(`\nResults written to ${outputPath}`);
console.log(JSON.stringify(report.metrics, null, 2));
if (!report.run_valid) process.exitCode = 1;
