import { screen } from "@testing-library/react";
import { json, mockApi, renderRoutes } from "../../test/render";
import stand from "../../test/fixtures/stand.json";
import StandPage from "./StandPage";

function showStand(available: boolean, profiles: string[]) {
  mockApi((_request, url) => {
    switch (url.pathname) {
      case "/v1/stand":
        return json({ ...stand, qdrant: [{ ...stand.qdrant[0], available, collections: available ? 0 : null }] });
      case "/v1/runs":
      case "/v1/builds":
        return json({ items: [], total: 0 });
      case "/v1/index-profiles":
        return json(profiles.map((id) => ({ id, valid: true })));
      case "/v1/scenarios":
        return json(["nfcorpus_vector", "nfcorpus_hybrid", "scifact_vector", "scifact_rerank"].map((id) => ({ id, valid: true })));
    }
  });
  renderRoutes([{ path: "/", element: <StandPage /> }], "/");
}

describe("первый индекс на стенде", () => {
  it("на чистом стенде открывает сборку nfcorpus с подтверждением", async () => {
    showStand(true, ["nfcorpus", "scifact"]);
    expect(await screen.findByRole("link", { name: "Собрать NFCorpus" })).toHaveAttribute("href", "/indexes/profiles/nfcorpus?build=1");
    expect(await screen.findByRole("link", { name: "Собрать SciFact" })).toHaveAttribute("href", "/indexes/profiles/scifact?build=1");
    expect(screen.getByRole("link", { name: "nfcorpus_hybrid" })).toHaveAttribute("href", "/scenarios/nfcorpus_hybrid");
    expect(screen.getByRole("link", { name: "scifact_rerank" })).toHaveAttribute("href", "/scenarios/scifact_rerank");
    expect(screen.queryByRole("link", { name: "Запустить сценарий" })).not.toBeInTheDocument();
  });

  it("при удалённом nfcorpus оставляет ссылку на библиотеку профилей", async () => {
    showStand(true, []);
    await screen.findByText("Стенд свободен");
    expect(screen.getByRole("link", { name: "Собрать индекс" })).toHaveAttribute("href", "/indexes?tab=profiles");
    expect(screen.queryByRole("link", { name: "Собрать NFCorpus" })).not.toBeInTheDocument();
  });

  it("недоступный Qdrant не считается пустым", async () => {
    showStand(false, ["nfcorpus"]);
    await screen.findByText("Стенд свободен");
    expect(screen.queryByRole("link", { name: "Собрать NFCorpus" })).not.toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "Запустить сценарий" }).length).toBeGreaterThan(0);
  });
});
