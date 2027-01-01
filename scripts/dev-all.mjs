import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("../", import.meta.url));
const offline = process.argv.includes("--offline");
const trackingAccuracy = process.argv.includes("--tracking-accuracy");
if (trackingAccuracy && !offline) {
  throw new Error("--tracking-accuracy requires --offline");
}
const rebuild = !offline || process.argv.includes("--build");
const compose = offline
  ? ["compose", "-f", "docker-compose.yml", "-f", "docker-compose.override.yml",
      "-f", "docker-compose.aifix.yml", "-f", "docker-compose.dualbranch.yml", "-f", "docker-compose.offline.yml"]
  : ["compose"];
if (trackingAccuracy) {
  compose.push("-f", "docker-compose.tracking-accuracy.yml");
  console.log("Tracking accuracy profile: 5 sampled frames/second (higher CPU cost).");
}

if (offline) {
  console.log("Switching to stored-video analysis; stopping Streaming and Airflow services...");
  const stopped = spawnSync("docker", ["compose", "stop", "simulator", "spark-stream", "spark-worker",
    "spark-master", "kafka", "kafka-init", "airflow-scheduler", "airflow-webserver", "airflow-init", "airflow-db"], {
    cwd: root, stdio: "inherit",
  });
  if (stopped.error || stopped.status !== 0) {
    console.error(stopped.error?.message || "Could not stop Streaming/Airflow services. Check the Docker Compose error above.");
    process.exit(stopped.status || 1);
  }
}

console.log(offline && !rebuild
  ? "Starting Offline with the installed Docker images and current project code..."
  : "Building and starting the TrafficLens backend...");
const backend = spawnSync("docker", [...compose, "up", "-d",
  ...(rebuild ? ["--build"] : []),
  ...(offline ? ["--wait", "--wait-timeout", "600"] : []),
], {
  cwd: root,
  stdio: "inherit",
});

if (backend.error || backend.status !== 0) {
  console.error(
    backend.error?.message || "Backend startup failed. Check the Docker Compose error above.",
  );
  if (!backend.error) {
    console.error("Backend container status and recent AI/API logs:");
    spawnSync("docker", [...compose, "ps", "-a"], { cwd: root, stdio: "inherit" });
    spawnSync("docker", [...compose, "logs", "--no-color", "--tail", "80", "ai", "api"], {
      cwd: root, stdio: "inherit",
    });
  }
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
