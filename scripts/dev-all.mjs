import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("../", import.meta.url));

console.log("Starting the TrafficLens backend...");
const backend = spawnSync("docker", ["compose", "up", "-d", "--build"], {
  cwd: root,
  stdio: "inherit",
});

if (backend.error || backend.status !== 0) {
  console.error(
    "Could not start the backend. Make sure Docker Desktop is running and check the errors above.",
  );
  process.exit(backend.status || 1);
}

// Process environment takes precedence over Vite's .env files.
process.env.VITE_SERVICE_MODE = "api";
process.env.VITE_API_BASE_URL ||= "http://localhost:8000/api";

const server = await createServer({
  root,
  server: { host: "0.0.0.0", port: 5173, strictPort: true, open: true },
});
await server.listen();
server.printUrls();
console.log(
  "Ctrl+C stops the frontend. To stop the backend: docker compose stop",
);

let stopping = false;
async function stop() {
  if (stopping) return;
  stopping = true;
  await server.close();
  process.exit(0);
}
process.on("SIGINT", stop);
process.on("SIGTERM", stop);
