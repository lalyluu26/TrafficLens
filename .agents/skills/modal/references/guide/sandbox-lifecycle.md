# Sandbox lifecycle

This page covers how a Sandbox moves from creation to termination: the states it
passes through, why it terminated, and how to control when it stops and when it
is ready for use.

## States

A Sandbox can have the following lifecycle states:

| State         | Meaning                                                                                                                  |
| ------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `created`     | Modal accepted the request and assigned the Sandbox an ID. It is waiting to be scheduled.                                |
| `scheduled`   | Modal assigned the Sandbox to a worker, which is preparing its resources and container.                                  |
| `starting`    | The container's entrypoint is running.                                                                                   |
| `ready`       | The [readiness probe](#readiness-probes) succeeded. (Occurs immediately after `starting` for Sandboxes without a probe.) |
| `terminating` | The Sandbox received a shutdown signal and is shutting down.                                                             |
| `terminated`  | The Sandbox has stopped running. Check its [`termination_reason`](#termination-reasons) to see why.                      |

To read a Sandbox's current lifecycle state, call
[`Sandbox.status()`](/docs/sdk/py/latest/Sandbox#status). It returns a `SandboxStatus` whose
`state` field is the current lifecycle state and whose `since` field is when the Sandbox
entered that state. Its `is_running` field is `True` while the Sandbox is `starting`, `ready`,
or `terminating`.

<CodeTabs>
  {#snippet python()}

```python fixture:sb_app
sb = modal.Sandbox.create(app=sb_app)

status = sb.status()
print(status.state)  # For example, SandboxState.SCHEDULED
print(status.since)  # When the Sandbox entered that state
print(status.is_running)  # False until the Sandbox reaches `starting`
```

{/snippet}

{#snippet python\_async()}

```python fixture:sb_app
sb = await modal.Sandbox.create.aio(app=sb_app)

status = await sb.status.aio()
print(status.state)  # For example, SandboxState.SCHEDULED
print(status.since)  # When the Sandbox entered that state
print(status.is_running)  # False until the Sandbox reaches `starting`
```

{/snippet}

{#snippet javascript()}

```javascript notest
const sb = await modal.sandboxes.create(app, image);

const status = await sb.status();
console.log(status.state); // For example, "scheduled"
console.log(status.since); // When the Sandbox entered that state
console.log(status.isRunning); // false until the Sandbox reaches `starting`
```

{/snippet}

{#snippet go()}

```go notest
sb, _ := mc.Sandboxes.Create(ctx, app, image, nil)

status, _ := sb.Status(ctx, nil)
fmt.Println(status.State)     // For example, scheduled
fmt.Println(status.Since)     // When the Sandbox entered that state
fmt.Println(status.IsRunning) // false until the Sandbox reaches `starting`
```

{/snippet} </CodeTabs>

For more information about why a Sandbox terminated, you can check its
[`termination_reason`](#termination-reasons) and `exit_code`.

## Termination reasons

A Sandbox that is `terminating` or `terminated` has a termination reason that explains why.
These are the possible termination reasons:

| Termination reason   | Meaning                                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `exited`             | The entrypoint exited on its own with code 0.                                                                         |
| `failed`             | The entrypoint exited on its own with a nonzero code.                                                                 |
| `start_failed`       | The Sandbox failed to start, for example because a Volume could not be mounted or a snapshot could not be restored.   |
| `scheduling_timeout` | The Sandbox was not assigned to a worker in time, for example because capacity was unavailable. (GPU Sandboxes only.) |
| `user_terminated`    | The Sandbox was explicitly terminated through the SDK or dashboard.                                                   |
| `app_stopped`        | The Sandbox's App was stopped.                                                                                        |
| `timeout`            | The Sandbox reached its configured `timeout`.                                                                         |
| `idle_timeout`       | The Sandbox reached its configured `idle_timeout`.                                                                    |
| `preempted`          | Modal preempted the Sandbox or its host. (GPU Sandboxes only.)                                                        |
| `memory_contention`  | The Sandbox exceeded its memory request while its host was low on memory.                                             |
| `memory_thrashing`   | The Sandbox spent too much time reclaiming memory at its limit.                                                       |
| `memory_limit`       | The Sandbox exceeded its memory limit.                                                                                |
| `platform_error`     | A platform error stopped the Sandbox. Check the status message for details when available.                            |
| `security_policy`    | A security policy violation stopped the Sandbox.                                                                      |
| `spend_limit`        | The Workspace or Environment reached its spend limit.                                                                 |

[`Sandbox.status()`](/docs/sdk/py/latest/Sandbox#status) reports the termination reason in its
`termination_reason` field. Some termination reasons come with more detail in the human-readable
`message` field.

Once the Sandbox is `terminated`, the `exit_code` field holds the exit code of its entrypoint.
This includes Sandboxes that didn't exit on their own: an entrypoint that is interrupted or
killed reports a code such as 130 or 137. `exit_code` is `None` only when there is no exit code
to report, for example because the Sandbox never started.

The `terminated_with_error` field tells you whether a terminated Sandbox ended in error, without
having to match individual termination reasons. It is `None` until the Sandbox is `terminated`.
After that, it is `False` when the termination reason is `exited`, `user_terminated`,
`idle_timeout`, or `app_stopped`, and `True` for every other reason.

`terminated_with_error` depends on the termination reason, not on the exit code. A Sandbox that
you terminate yourself did not end in error, even if its entrypoint exits with a nonzero code
when it is interrupted. A Sandbox that reaches its `timeout` ended in error, while one that
reaches its `idle_timeout` did not. Prefer this field when you only need to know whether
something went wrong, because its meaning stays the same as new termination reasons are added.

<CodeTabs>
  {#snippet python()}

```python fixture:sb_app
# The entrypoint exits on its own with a nonzero code
sb = modal.Sandbox.create("sh", "-c", "exit 3", app=sb_app)
sb.wait()

status = sb.status()
print(status.termination_reason)  # SandboxTerminationReason.FAILED
print(status.exit_code)  # 3
print(status.terminated_with_error)  # True
```

{/snippet}

{#snippet python\_async()}

```python fixture:sb_app
# The entrypoint exits on its own with a nonzero code
sb = await modal.Sandbox.create.aio("sh", "-c", "exit 3", app=sb_app)
await sb.wait.aio()

status = await sb.status.aio()
print(status.termination_reason)  # SandboxTerminationReason.FAILED
print(status.exit_code)  # 3
print(status.terminated_with_error)  # True
```

{/snippet}

{#snippet javascript()}

```javascript notest
// The entrypoint exits on its own with a nonzero code
const sb = await modal.sandboxes.create(app, image, {
  command: ["sh", "-c", "exit 3"],
});
await sb.wait();

const status = await sb.status();
console.log(status.terminationReason); // "failed"
console.log(status.exitCode); // 3
console.log(status.terminatedWithError); // true
```

{/snippet}

{#snippet go()}

```go notest
// The entrypoint exits on its own with a nonzero code
sb, _ := mc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
	Command: []string{"sh", "-c", "exit 3"},
})
sb.Wait(ctx, nil)

status, _ := sb.Status(ctx, nil)
fmt.Println(status.TerminationReason) // failed
if status.ExitCode != nil {
	fmt.Println(*status.ExitCode) // 3
}
if status.TerminatedWithError != nil {
	fmt.Println(*status.TerminatedWithError) // true
}
```

{/snippet} </CodeTabs>

## Timeouts

Sandboxes have a default maximum lifetime of 5 minutes. You can change this by passing
a `timeout` of up to 24 hours to the `Sandbox.create(...)` function.

<CodeTabs>
  {#snippet python()}

```python fixture:sb_app
sb = modal.Sandbox.create(app=sb_app, timeout=10*60)  # 10 minutes
```

{/snippet}

{#snippet python\_async()}

```python fixture:sb_app
sb = await modal.Sandbox.create.aio(app=sb_app, timeout=10*60)  # 10 minutes
```

{/snippet}

{#snippet javascript()}

```javascript notest
const sb = await modal.sandboxes.create(app, image, {
  timeoutMs: 10 * 60 * 1000, // 10 minutes
});
```

{/snippet}

{#snippet go()}

```go notest
sb, err := mc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
	Timeout: 10 * time.Minute,
})
```

{/snippet} </CodeTabs>

If you need a Sandbox to run for more than 24 hours, we recommend using
[Filesystem Snapshots](/docs/guide/sandbox-snapshots) to preserve its state,
and then restore from that snapshot with a subsequent Sandbox.

## Idle Timeouts

Sandboxes can also be automatically terminated after a period of inactivity - you can do this by setting the `idle_timeout` parameter. A Sandbox is considered active if any of the following are true:

1. It has an active [command](/docs/guide/sandbox-spawn) running (via [`sb.exec(...)`](/docs/sdk/py/latest/Sandbox#exec))
2. Its stdin is being written to (via [`sb.stdin.write()`](/docs/sdk/py/latest/Sandbox#stdin))
3. It has an open TCP connection over one of its [Tunnels](/docs/guide/tunnels)

## Readiness Probes

After a Sandbox starts, you often need to run custom initialization logic before it's
ready for use — pulling code with `git pull`, installing dependencies, starting a server,
writing config files, or other setup that isn't baked into the image. Readiness probes
give you a way to track when that initialization is complete, so you don't have to build
the polling or signaling yourself. Modal also uses probe results to give you
observability into how long this startup phase typically takes.

A readiness probe is a check that Modal runs automatically inside the Sandbox at a
configurable interval. Calling `wait_until_ready()` on a Sandbox will block until
the probe succeeds, or when the Sandbox has started if no probe is configured.

There are two types of readiness probes:

* **TCP probe** — Checks whether a TCP port inside the Sandbox is accepting connections.
  This is the most common choice when your startup logic includes launching a server.
* **Exec probe** — Runs an arbitrary command inside the Sandbox and succeeds when the
  command exits with status code 0. Use this for any other readiness condition: checking
  that a file exists, verifying a setup script has completed, confirming dependencies are
  installed, etc.

Both probe types accept an `interval_ms` parameter (default: 100ms) that controls how
frequently the check is retried until it succeeds.

### TCP readiness probe

Use a TCP probe when your Sandbox starts a server and you want to wait until
it's listening on a port:

<CodeTabs>
  {#snippet python()}

```python fixture:sb_app
sb = modal.Sandbox.create(
    "python3", "-m", "http.server", "8080",
    readiness_probe=modal.Probe.with_tcp(8080),
    app=sb_app,
)

# Blocks until port 8080 is accepting connections
sb.wait_until_ready()

# The server is now ready — interact with it via tunnels, exec, etc.
sb.terminate()
```

{/snippet}

{#snippet python\_async()}

```python fixture:sb_app
sb = await modal.Sandbox.create.aio(
    "python3", "-m", "http.server", "8080",
    readiness_probe=modal.Probe.with_tcp(8080),
    app=sb_app,
)

# Blocks until port 8080 is accepting connections
await sb.wait_until_ready.aio()

# The server is now ready — interact with it via tunnels, exec, etc.
await sb.terminate.aio()
```

{/snippet}

{#snippet javascript()}

```javascript notest
import { ModalClient, Probe } from "modal";

const modal = new ModalClient();
const app = await modal.apps.fromName("my-app", { createIfMissing: true });
const image = modal.images.fromRegistry("python:3.13-slim");

const sb = await modal.sandboxes.create(app, image, {
  command: ["python3", "-m", "http.server", "8080"],
  readinessProbe: Probe.withTcp(8080),
});

// Blocks until port 8080 is accepting connections
await sb.waitUntilReady();

// The server is now ready — interact with it via tunnels, exec, etc.
await sb.terminate();
```

{/snippet}

{#snippet go()}

```go notest
package main

import (
	"context"
	"time"

	modal "github.com/modal-labs/modal-client/go"
)

func main() {
	ctx := context.Background()
	mc, _ := modal.NewClient()

	app, _ := mc.Apps.FromName(ctx, "my-app", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	image := mc.Images.FromRegistry("python:3.13-slim", nil)
	probe, _ := modal.NewTCPProbe(8080, nil)

	sb, _ := mc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command:        []string{"python3", "-m", "http.server", "8080"},
		ReadinessProbe: probe,
	})

	// Blocks until port 8080 is accepting connections
	sb.WaitUntilReady(ctx, 5*time.Minute)

	// The server is now ready — interact with it via tunnels, exec, etc.
	sb.Terminate(ctx, nil)
}
```

{/snippet} </CodeTabs>

### Exec readiness probe

Use an exec probe when readiness depends on something other than a TCP port — for
example, waiting for a file to be created or a setup script to complete:

<CodeTabs>
  {#snippet python()}

```python fixture:sb_app
sb = modal.Sandbox.create(
    "bash", "-c", "sleep 5 && touch /tmp/ready && sleep 3600",
    readiness_probe=modal.Probe.with_exec(
        "sh", "-c", "test -f /tmp/ready",
        interval_ms=250,
    ),
    app=sb_app,
)

# Blocks until "test -f /tmp/ready" exits with code 0
sb.wait_until_ready()

# The sandbox is now ready
p = sb.exec("cat", "/tmp/ready")
sb.terminate()
```

{/snippet}

{#snippet python\_async()}

```python fixture:sb_app
sb = await modal.Sandbox.create.aio(
    "bash", "-c", "sleep 5 && touch /tmp/ready && sleep 3600",
    readiness_probe=modal.Probe.with_exec(
        "sh", "-c", "test -f /tmp/ready",
        interval_ms=250,
    ),
    app=sb_app,
)

# Blocks until "test -f /tmp/ready" exits with code 0
await sb.wait_until_ready.aio()

# The sandbox is now ready
p = await sb.exec.aio("cat", "/tmp/ready")
await sb.terminate.aio()
```

{/snippet}

{#snippet javascript()}

```javascript notest
import { ModalClient, Probe } from "modal";

const modal = new ModalClient();
const app = await modal.apps.fromName("my-app", { createIfMissing: true });
const image = modal.images.fromRegistry("python:3.13-slim");

const sb = await modal.sandboxes.create(app, image, {
  command: ["bash", "-c", "sleep 5 && touch /tmp/ready && sleep 3600"],
  readinessProbe: Probe.withExec(["sh", "-c", "test -f /tmp/ready"], {
    intervalMs: 250,
  }),
});

// Blocks until "test -f /tmp/ready" exits with code 0
await sb.waitUntilReady();

// The sandbox is now ready
await sb.terminate();
```

{/snippet}

{#snippet go()}

```go notest
package main

import (
	"context"
	"time"

	modal "github.com/modal-labs/modal-client/go"
)

func main() {
	ctx := context.Background()
	mc, _ := modal.NewClient()

	app, _ := mc.Apps.FromName(ctx, "my-app", &modal.AppFromNameParams{
		CreateIfMissing: true,
	})
	image := mc.Images.FromRegistry("python:3.13-slim", nil)
	probe, _ := modal.NewExecProbe(
		[]string{"sh", "-c", "test -f /tmp/ready"},
		&modal.ExecProbeParams{Interval: 250 * time.Millisecond},
	)

	sb, _ := mc.Sandboxes.Create(ctx, app, image, &modal.SandboxCreateParams{
		Command:        []string{"bash", "-c", "sleep 5 && touch /tmp/ready && sleep 3600"},
		ReadinessProbe: probe,
	})

	// Blocks until "test -f /tmp/ready" exits with code 0
	sb.WaitUntilReady(ctx, 5*time.Minute)

	// The sandbox is now ready
	sb.Terminate(ctx, nil)
}
```

{/snippet} </CodeTabs>

**Note:** Readiness probes will run for a maximum of 5 minutes. If the probe does not
succeed within that window, `wait_until_ready()` will raise a
`modal.exception.TimeoutError`. This is Modal's own error class rather than the
builtin `TimeoutError`, so a bare `except TimeoutError` will not catch it. The probe
timeout does **not** automatically terminate the Sandbox — you may want to catch the
error and explicitly terminate the Sandbox if readiness is never achieved:

<CodeTabs>
  {#snippet python()}

```python notest
try:
    sb.wait_until_ready()
except modal.exception.TimeoutError:
    print("Sandbox failed to become ready")
    sb.terminate()
```

{/snippet}

{#snippet python\_async()}

```python notest
try:
    await sb.wait_until_ready.aio()
except modal.exception.TimeoutError:
    print("Sandbox failed to become ready")
    await sb.terminate.aio()
```

{/snippet}

{#snippet javascript()}

```javascript notest
try {
  await sb.waitUntilReady();
} catch (err) {
  console.log("Sandbox failed to become ready");
  await sb.terminate();
}
```

{/snippet}

{#snippet go()}

```go notest
if err := sb.WaitUntilReady(ctx, 5*time.Minute); err != nil {
	fmt.Println("Sandbox failed to become ready")
	sb.Terminate(ctx, nil)
}
```

{/snippet} </CodeTabs>

Calling `wait_until_ready()` after the Sandbox has been terminated will raise an
error. If the Sandbox has already become ready, the method returns immediately.
