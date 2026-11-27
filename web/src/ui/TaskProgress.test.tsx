import { screen } from "@testing-library/react";
import { renderRoutes } from "../test/render";
import { TaskProgress } from "./TaskProgress";

it("показывает ожидание HNSW в коллекциях, без скорости документов", () => {
  const time = new Date().toISOString();
  renderRoutes([{ path: "/", element: <TaskProgress kind="build" state="running" startedAt={time}
    progress={{ stage: "hnsw", done: 0, total: 2, first_at: time, updated_at: time }} /> }], "/");
  expect(screen.getByText(/Построение HNSW/)).toBeInTheDocument();
  expect(screen.getByRole("progressbar", { name: "Прогресс: 0 из 2 коллекций" })).toBeInTheDocument();
  expect(screen.queryByText("док./с")).not.toBeInTheDocument();
});
