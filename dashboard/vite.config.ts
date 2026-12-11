import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Built files are served by the FastAPI app at /dashboard/. In dev, API calls go to the Python server.
export default defineConfig({
  base: "/dashboard/",
  plugins: [react()],
  server: { port: 5173, proxy: { "/v1": "http://localhost:8000" } },
  test: { environment: "node" },
});
