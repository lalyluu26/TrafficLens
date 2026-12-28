# Persistence

Sandboxes are ephemeral (single-session) by default, but can opt into persistence to pause and resume across multiple sessions.

Ephemeral Sandboxes don't persist memory or filesystem state. Their state is discarded when they terminate.

This allows for high concurrency, high availability, and low cost, and is a privacy-respecting default for data retention. But many reinforcement learning rollout and agentic applications need state to outlive a single session, for example in long-running but mostly inactive Sandboxes. Modal offers several ways to persist it:

| Product                                                                 | State persisted                     | Key use cases                                                 |
| ----------------------------------------------------------------------- | ----------------------------------- | ------------------------------------------------------------- |
| Persistent Sandboxes                                                    | identity, filesystem, configuration | Background agents                                             |
| Filesystem snapshots (incl. exit and directory kinds)                   | filesystem                          | Background agents, CI/CD                                      |
| Memory snapshots                                                        | memory, filesystem, configuration   | Computer use, cold start optimization, RL rollout preemption. |
| Volumes                                                                 | filesystem                          | Centralized agent data management                             |
| [CloudBucketMount](/docs/guide/cloud-bucket-mounts#cloud-bucket-mounts) | filesystem                          | Data residency; Backup outside Modal.                         |
| Filesystem API                                                          | filesystem                          | Lightweight file extraction at runtime                        |

## When to use Persistent Sandboxes

Persistent Sandboxes provide an abstraction allowing users to interact with a Sandbox over long periods (≥1 day) and across many pause/resume boundaries. Persistent Sandboxes are a natural fit for cloud agents, background agents, preview servers, and devboxes.

Ephemeral Sandboxes work well for [CI/CD](/docs/examples/ci-on-modal), evals, RL rollouts, and Computer Use. For these applications consistent Sandbox identity and pause/resume is unnecessary, and the use cases benefit from the faster scheduling and higher concurrency of ephemeral Sandboxes.

See [Persistent Sandboxes](#persistent-sandboxes) for guidance on adopting and operating Persistent Sandboxes.

## Sandboxes and filesystem snapshot persistence

Filesystem snapshotting is the workhorse of Sandbox persistence. Modal allows users to snapshot a rootfs, a rootfs subdirectory, and [sidecars](/docs/guide/sandbox-sidecars#sandbox-sidecars).

Snapshotting can create save points within a Sandbox’s lifetime, and maintain a consistent, long-running agent session across multiple ephemeral Sandboxes by snapshotting on [sandbox exit](/docs/guide/sandbox-snapshots#exit-snapshots).

Filesystem snapshots are incremental and support high concurrency on both creation and restore (see our [Sandbox scale](/docs/guide/sandbox-scale) guide for numbers). A small diff, say from a source code edit, can snapshot in milliseconds and be forked across hundreds of new Sandboxes *per second* on Team and Enterprise plans.

Filesystem snapshotting produces standard [Images](/docs/guide/images#images), so they are interoperable with Modal’s image building APIs.

For convenient access to the persistence of filesystem snapshotting, look at using [**Persistent Sandboxes**](#persistent-sandboxes). Background agents which pause and resume in milliseconds via the Persistent Sandbox API are using filesystem snapshots under the hood.

## Sandboxes and memory snapshot persistence

Sandbox memory snapshots save the full execution state of a Sandbox: running processes, memory contents, and generally everything loaded in kernel and userspace memory (note that open TCP connections are closed when a snapshot is taken).

A key use case of memory snapshot persistence is Sandbox time-to-ready restore time. When tackling computer use problems, Windows desktop application state is often expensive (>1 minute latency) to restore after boot.

Any Sandbox application which is difficult to resume quickly from disk state alone can benefit from memory snapshots.

Memory snapshotting also aids in RL rollout management. By snapshotting all Sandbox program state, rollout sessions can be [resumed without command-log replay](https://arxiv.org/pdf/2609.22978), and trajectories avoid the bias of program state loss.

See the Sandbox [memory snapshots](/docs/guide/sandbox-snapshots#memory-snapshots) guide for details on usage.

## Sandboxes and Volumes

Volumes are a high-performance distributed file system for Modal applications. Sandboxes can have one or more Volumes attached, and writes to mounted Volumes persist beyond the Sandbox lifecycle.

A common pattern is to have a single Volume mounted into many Sandboxes, each writing into a unique subdirectory. Using [subdirectory mounts](/docs/guide/sandbox-files#mounting-a-subdirectory), Sandbox reads and writes are isolated from each other, but the Volume remains a central store of data for analysis and observability. For example, each Sandbox could write logs and working documents into their subdirectory for later offline aggregation and processing.

Volumes can also be used as a shared, mutable store of common data which is attached read-only to all Sandboxes in an App. [Directory snapshot](/docs/guide/sandbox-snapshots#directory-snapshots) mounts are another method of sharing common data, but as immutable snapshots they are less ergonomic to update.

Finally, Volumes are the suitable method of reading and mutating very large datasets (≥ 1 TiB).

Avoid application architectures which require one Volume per Sandbox or per agent session. Volumes are not designed to be created and deleted as frequently as Sandboxes.

## Sandboxes and CloudBucketMount

The [`modal.CloudBucketMount`](/docs/sdk/py/latest/CloudBucketMount) is a mutable volume that allows for both reading and writing files from a cloud bucket such as AWS S3.

CloudBucketMount allows customers to fulfill [data residency](/docs/guide/data-residency#data-residency-on-modal) requirements on Modal, but otherwise we recommend using Volumes with Sandboxes due to [CloudBucketMount limitations](/docs/guide/cloud-bucket-mounts#limitations-and-troubleshooting) and their lower performance compared with Volumes.

## Persistent Sandboxes

<Callout variant="alpha">

Use the latest release of the Modal SDK. Persistent Sandboxes may not work as
expected with older versions.

Persistent Sandboxes have different rate limits and total Sandbox limits from
[regular Sandboxes](/docs/guide/sandbox-scale#sandbox-scheduling). Please
[contact us](https://modal.com/slack) if you need an increase.

</Callout>

A Persistent Sandbox is a [Sandbox](/docs/guide/sandboxes) that can pause and resume. Pausing ends the current session and snapshots its filesystem. Resuming starts a new container from that snapshot, possibly on a different host. The Sandbox keeps the same identity and configuration across sessions.

By default, Modal Sandboxes are ephemeral. Opt into persistence when creating the Sandbox, as shown below.

### Usage

Define your Sandbox using an idempotent entrypoint command. It runs at the start of every session and must be able to either initialize the Sandbox or restore its state from the saved filesystem.

We also recommend adding a [readiness probe](/docs/guide/sandbox-lifecycle#readiness-probes) if your entrypoint needs time to set up. In each session, `exec()` calls and inbound tunnel connections wait for the probe to pass, so they don't reach the Sandbox before it's ready.

<Callout variant="info">

The creation option and pause and resume methods shown below are [experimental SDK APIs](/docs/guide/feature-maturity#experimental-sdk). Their names and behavior may change.
We recommend using the latest SDK version with this feature.

</Callout>

By default, SDK operations such as `exec()` automatically resume a paused Sandbox. Reading logs and listing tunnels work on a paused Sandbox without resuming it. See [Exception types](#exception-types) for when an operation reports `SandboxPaused` instead.

The following examples wait for the Sandbox's session to stop, look up the Sandbox by its ID, and implicitly resume it to read a file from the previous session.

<CodeTabs>
  {#snippet python()}

```python notest
import modal

app = modal.App.lookup("persistent-sandbox-example", create_if_missing=True)

sb = modal.Sandbox.create(app=app, timeout=None, _experimental_persistent=True)
sb.exec("bash", "-c", "echo hello > /root/state.txt").wait()
sandbox_id = sb.object_id  # "sx-..."

sb._experimental_pause(wait=True)

# Later, possibly from another process, look up the Sandbox by its ID.
sb = modal.Sandbox.from_id(sandbox_id)
p = sb.exec("cat", "/root/state.txt")
print(p.stdout.read())  # "hello\n"

sb.terminate()
```

{/snippet}

{#snippet javascript()}

```javascript notest
import { ModalClient } from "modal";

const modal = new ModalClient();
const app = await modal.apps.fromName("persistent-sandbox-example", {
  createIfMissing: true,
});
const image = modal.images.fromRegistry("python:3.13-slim");

let sb = await modal.sandboxes.create(app, image, {
  experimentalPersistent: true,
});
await (await sb.exec(["bash", "-c", "echo hello > /root/state.txt"])).wait();
const sandboxId = sb.sandboxId; // "sx-..."

await sb.experimentalPause({ wait: true });

// Later, possibly from another process, look up the Sandbox by its ID.
sb = await modal.sandboxes.fromId(sandboxId);
const p = await sb.exec(["cat", "/root/state.txt"]);
console.log(await p.stdout.readText()); // "hello\n"

await sb.terminate();
```

{/snippet}
{#snippet go()}

```go notest
package main

import (
	"context"
	"fmt"
	"io"

	modal "github.com/modal-labs/modal-client/go"
)

func main() {
	ctx := context.Background()
	mc, _ := modal.NewClient()

	app, _ := mc.Apps.FromName(ctx, "persistent-sandbox-example", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	image := mc.Images.FromRegistry("python:3.13-slim", nil)

	sb, _ := mc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		ExperimentalPersistent: true,
	})
	write, _ := sb.Exec(ctx, []string{"bash", "-c", "echo hello > /root/state.txt"}, nil)
	write.Wait(ctx, nil)
	sandboxID := sb.SandboxID // "sx-..."

	if err := sb.ExperimentalPause(ctx, &modal.SandboxExperimentalPauseParams{Wait: true}); err != nil {
		panic(err)
	}

	// Later, possibly from another process, look up the Sandbox by its ID.
	sb, _ = mc.Sandboxes.FromID(ctx, sandboxID, nil)
	p, err := sb.Exec(ctx, []string{"cat", "/root/state.txt"}, nil)
	if err != nil {
		panic(err)
	}
	out, _ := io.ReadAll(p.Stdout)
	fmt.Print(string(out)) // "hello\n"

	sb.Terminate(ctx, nil)
}
```

{/snippet} </CodeTabs>

Pausing ends the current session, whereas **terminating** a Persistent Sandbox (`sb.terminate()`) ends it permanently in a way where it can no longer resume.

A Persistent Sandbox can pause because of an explicit pause, a session timeout, or an idle timeout.

### Responding to a pause

When the session stops, the runtime sends `SIGINT` to the entrypoint process if it is running. Handle the signal and save any in-memory state you need to disk before exiting.

### What resets on resume

* **Processes and in-memory state.** The new container runs the original entrypoint from the beginning. Processes from the previous session, including commands started with `exec()`, don't carry over. Their memory, shell variables, and open file descriptors are lost. Restart any commands you still need.
* **Open network connections.** Connections to the old session close, including WebSockets. Tunnel addresses, encrypted and unencrypted, stay the same. Sandbox Connect Tokens work across sessions until they expire. Reconnect once your service is listening in the new session.
* **Sidecar containers.** Recreate any sidecars you need after resuming.

### Configuration options

Optionally set these when creating the Persistent Sandbox. The options are specified in `experimental_options` in Python, `experimentalOptions` in JavaScript, or `ExperimentalOptions` in Go. Time values are whole seconds.

| Option                                    | Default | Description                                                                                                                                                                                                     |
| ----------------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `persistent_sandbox_session_timeout`      | `3600`  | Session duration limit, from 10 to 86400 seconds.                                                                                                                                                               |
| `persistent_sandbox_session_idle_timeout` | `300`   | How long a session can be idle before the Sandbox pauses, from 1 to 86400 seconds.                                                                                                                              |
| `drain_timeout_secs`                      | `60`    | How long running `exec()` commands can finish before the session stops. New `exec()` commands are refused while draining. Must be between 1 and 600 seconds and shorter than the session timeout.               |
| `resume_on_connect`                       | `false` | Lets a connection to an encrypted or unencrypted port, or a request with a valid token to a Sandbox Connect Token's URL, resume a paused Sandbox. Can't be used with blocked network access or a custom domain. |

For example, to allow sessions of up to four hours and pause after 30 minutes of inactivity:

<CodeTabs>
  {#snippet python()}

```python notest
sb = modal.Sandbox.create(
    app=app,
    timeout=None,
    _experimental_persistent=True,
    experimental_options={
        "persistent_sandbox_session_timeout": 4 * 60 * 60,
        "persistent_sandbox_session_idle_timeout": 30 * 60,
    },
)
```

{/snippet}
{#snippet javascript()}

```javascript notest
const sb = await modal.sandboxes.create(app, image, {
  experimentalPersistent: true,
  experimentalOptions: {
    persistent_sandbox_session_timeout: 4 * 60 * 60,
    persistent_sandbox_session_idle_timeout: 30 * 60,
  },
});
```

{/snippet}
{#snippet go()}

```go notest
sb, err := mc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
	ExperimentalPersistent: true,
	ExperimentalOptions: map[string]any{
		"persistent_sandbox_session_timeout":      4 * 60 * 60,
		"persistent_sandbox_session_idle_timeout": 30 * 60,
	},
})
```

{/snippet} </CodeTabs>

### Requiring explicit resume

To require explicit resume for all Persistent Sandbox handles, set the `MODAL_SANDBOX_EXPLICIT_RESUME=1` environment variable or set `sandbox_explicit_resume = true` in your `.modal.toml` profile. Both default to off, so work such as `exec()` resumes a paused Sandbox automatically.

With this setting enabled, SDK operations such as `exec()` report `SandboxPaused` instead of resuming a paused Sandbox. Explicitly resume the Sandbox, then retry the operation. This setting doesn't currently affect tunnel connections, which are controlled separately by `resume_on_connect`.

### Exception types

Persistent Sandboxes sometimes report their lifecycle state through the following exceptions. The Python SDK raises them, the JavaScript SDK throws them, and the Go SDK returns them as errors.

| Exception                | When                                                                                                                                                                                                                                                                       | What to do                                                                                                                                                                                                                                         |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SandboxPaused`          | The session has stopped or is shutting down, and the SDK can't resume it implicitly. This happens when [explicit resume](#requiring-explicit-resume) is enabled, or when the operation depends on a stale handle to an old session such as a running command or a sidecar. | Explicitly resume the Sandbox, then retry. Recreate any processes or sidecars you need. If an `exec()` command was interrupted, check that it's safe to run again. If this happens often, increase [`drain_timeout_secs`](#configuration-options). |
| `SandboxTerminatedError` | An interaction was requested after the Persistent Sandbox was terminated.                                                                                                                                                                                                  | Start a new Sandbox. A terminated Sandbox can't be resumed.                                                                                                                                                                                        |

### Performance

A paused Persistent Sandbox can resume in as little as 100 ms.

Once running, a Persistent Sandbox has the same runtime performance as an ephemeral Sandbox.

### Limitations

Persistent Sandboxes don’t yet support these Sandbox features:

* **Standard timeouts.** Leave the regular timeout and idle timeout unset (in Python, explicitly pass `timeout=None`). Use the [experimental session timeout options](#configuration-options) instead.
* **GPUs.** Persistent Sandboxes don't support GPUs.
* **Entrypoint PTYs and streams.** You can't attach a PTY to the entrypoint or access its stdin, stdout, or stderr directly. Use `exec()` for interactive commands and the Sandbox's logs to read entrypoint output. The SDK's logs method reads the logs of every session.
* **Memory snapshots.** The filesystem is saved between sessions, but memory isn't.
* **Environment variables and ephemeral credentials.** Use a named [Secret](/docs/guide/secrets) to pass environment variables. Locally defined Secrets such as `Secret.from_dict` aren't supported.
* **Updating a running Sandbox.** Changing the network policy or outbound policy, changing tags, renaming the Sandbox, and mounting or unmounting Images aren't supported.
* **Sandbox status.** `Sandbox.status()` isn't supported yet.
* **Listing a whole Environment.** `Sandbox.list()` without an App ID lists every Sandbox in the current Environment, which is deprecated, and leaves out Persistent Sandboxes. Pass an App ID to include them.
* **HTTP/3 tunnels.** Persistent Sandboxes support encrypted and unencrypted TCP tunnels, but not HTTP/3.

If any of these limitations is a blocker, please contact us on [Slack](https://modal.com/slack) or at <support@modal.com>.
