import { screen } from "@testing-library/react";
import { json, mockApi, renderRoutes } from "../../test/render";
import BuildPage from "./BuildPage";

it.each([
  ["nfcorpus", "hybrid", "scifact"],
  ["scifact", "rerank", "nfcorpus"],
])("после сборки %s предлагает только сценарии её коллекции", async (dataset, variant, other) => {
  const ref = (collection: string) => ({ endpoint: "http://localhost:6333", collection });
  const names = ["nfcorpus_vector", "nfcorpus_hybrid", "scifact_vector", "scifact_rerank"];
  mockApi((_request, url) => {
    if (url.pathname === "/v1/builds/build_1") return json({
      id: "build_1", profile: dataset, profile_id: dataset, profile_file: "unchanged",
      state: "completed", position: null, dataset: `hf:BeIR/${dataset}`, targets: [ref(dataset)],
      warnings: [], progress: null, failure: null, result: { documents: 2 }, build_dir: "results/builds/build_1",
      enqueued_at: "2026-11-26T00:00:00Z", started_at: "2026-11-26T00:00:00Z", finished_at: "2026-11-26T00:01:00Z",
    });
    if (url.pathname === "/v1/scenarios") return json(names.map((id) => ({
      id, valid: true, collections: [ref(id.slice(0, id.indexOf("_")))],
    })));
  });
  renderRoutes([{ path: "/builds/:id", element: <BuildPage /> }], "/builds/build_1");
  expect(await screen.findByRole("link", { name: `Открыть ${dataset}_vector` })).toHaveAttribute("href", `/scenarios/${dataset}_vector`);
  expect(screen.getByRole("link", { name: `Открыть ${dataset}_${variant}` })).toHaveAttribute("href", `/scenarios/${dataset}_${variant}`);
  expect(screen.queryByRole("link", { name: `Открыть ${other}_vector` })).not.toBeInTheDocument();
});
