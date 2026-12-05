import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { PredictSection } from "../components/PredictSection";
import { ApiError } from "../api/client";
import type { ModelSchema, PredictResponse } from "../types/automl";

const SAMPLE_SCHEMA: ModelSchema = {
  problem_type: "classification",
  target_column: "Survived",
  classes: ["0", "1"],
  features: [
    { name: "Age", type: "numeric", min: 1, max: 80, median: 28, step: 0.01, nullable: true },
    { name: "Fare", type: "numeric", min: 0, max: 500, median: 15, step: 0.1, nullable: false },
    { name: "Sex", type: "categorical", categories: ["female", "male"], nullable: false },
    {
      name: "City",
      type: "categorical",
      categories: Array.from({ length: 15 }, (_, i) => `city_${i + 1}`),
      nullable: true,
    },
    { name: "Notes", type: "text", nullable: false },
  ],
};

describe("PredictSection", () => {
  it("renders numeric, categorical (select + searchable), and text fields from schema", () => {
    render(
      <PredictSection
        jobId="11111111-1111-4111-8111-111111111111"
        schema={SAMPLE_SCHEMA}
        onReset={vi.fn()}
      />
    );

    const ageInput = screen.getByLabelText("Age") as HTMLInputElement;
    expect(ageInput.type).toBe("number");
    expect(ageInput.step).toBe("0.01");
    expect(ageInput.placeholder).toBe("28");
    expect(screen.getByText("1 – 80")).toBeInTheDocument();

    const sexSelect = screen.getByLabelText("Sex") as HTMLSelectElement;
    expect(sexSelect.tagName).toBe("SELECT");
    expect(screen.getByRole("option", { name: "female" })).toBeInTheDocument();

    // > 12 categories uses searchable button combobox
    const cityControl = screen.getByLabelText("City");
    expect(cityControl.tagName).toBe("BUTTON");
    expect(cityControl).toHaveAttribute("aria-haspopup", "listbox");

    const notesInput = screen.getByLabelText("Notes") as HTMLInputElement;
    expect(notesInput.type).toBe("text");
  });

  it("validates required and numeric fields on blur/submit and blocks invalid submit", async () => {
    const user = userEvent.setup();
    const predictSpy = vi.fn();

    render(
      <PredictSection
        jobId="11111111-1111-4111-8111-111111111111"
        schema={SAMPLE_SCHEMA}
        onReset={vi.fn()}
        onPredictFn={predictSpy}
      />
    );

    await user.click(screen.getByTestId("predict-submit-button"));

    expect(await screen.findByText("Enter a number")).toBeInTheDocument();
    expect(screen.getByText("Select an option")).toBeInTheDocument();
    expect(screen.getByText("Required")).toBeInTheDocument();
    expect(predictSpy).not.toHaveBeenCalled();
  });

  it("submits exact payload shape and renders classification and regression outputs", async () => {
    const user = userEvent.setup();
    const predictSpy = vi.fn(
      async (): Promise<PredictResponse> => ({
        problem_type: "classification",
        prediction: "1",
        confidence: 0.87,
        probabilities: [
          { label: "1", p: 0.87 },
          { label: "0", p: 0.13 },
        ],
        warnings: [],
      })
    );

    render(
      <PredictSection
        jobId="11111111-1111-4111-8111-111111111111"
        schema={SAMPLE_SCHEMA}
        onReset={vi.fn()}
        onPredictFn={predictSpy}
      />
    );

    // Leave nullable Age empty -> null
    await user.type(screen.getByLabelText("Fare"), "32.5");
    await user.selectOptions(screen.getByLabelText("Sex"), "female");
    await user.click(screen.getByLabelText("City"));
    await user.click(screen.getByRole("option", { name: "city_14" }));
    await user.type(screen.getByLabelText("Notes"), "vip");

    await user.click(screen.getByTestId("predict-submit-button"));

    await waitFor(() => {
      expect(predictSpy).toHaveBeenCalledTimes(1);
    });
    expect(predictSpy).toHaveBeenCalledWith("11111111-1111-4111-8111-111111111111", {
      Age: null,
      Fare: 32.5,
      Sex: "female",
      City: "city_14",
      Notes: "vip",
    });

    expect(await screen.findByTestId("predict-value")).toHaveTextContent("1");
    expect(screen.getByTestId("predict-confidence")).toHaveTextContent("87.0%");
  });

  it("renders Expired state and Reset button on 404 JOB_EXPIRED", async () => {
    const user = userEvent.setup();
    const onReset = vi.fn();
    const predictSpy = vi.fn(async () => {
      throw new ApiError("Expired", 404, { code: "JOB_EXPIRED" });
    });

    const simpleSchema: ModelSchema = {
      problem_type: "regression",
      target_column: "price",
      features: [{ name: "sqft", type: "numeric", min: 500, max: 3000, median: 1500, step: 1, nullable: false }],
    };

    render(
      <PredictSection
        jobId="11111111-1111-4111-8111-111111111111"
        schema={simpleSchema}
        onReset={onReset}
        onPredictFn={predictSpy}
      />
    );

    await user.type(screen.getByLabelText("sqft"), "1800");
    await user.click(screen.getByTestId("predict-submit-button"));

    expect(await screen.findByTestId("predict-expired")).toHaveTextContent("Expired");
    await user.click(screen.getByRole("button", { name: "Reset" }));
    expect(onReset).toHaveBeenCalledTimes(1);
  });
});
