# Using OIDC to authenticate to Modal

<Callout variant="beta" />

<Callout variant="gated-feature">
Workspace Owners and Managers can create OIDC trusts if their Workspace is
on a <a href="/pricing">Team or Enterprise plan</a>.
</Callout>

OIDC trusts let a workload running outside of Modal, such as a CI job, a
Kubernetes pod, or a cloud VM, authenticate to Modal without a stored Modal
token. The workload presents an identity token issued by its own platform, and
Modal exchanges it for a short-lived access token that works with the Modal SDKs.

This guide covers workloads calling *into* Modal. To authenticate your Modal
Functions and Sandboxes to external services like AWS, see
[Using OIDC to authenticate to external services](/docs/guide/oidc-integration).

## How it works

Many platforms act as [OIDC](https://openid.net/developers/how-connect-works/)
issuers: they give each workload a signed JWT describing
what it is, such as the repository and branch of a CI job. This identity token
proves who the workload is, but grants nothing on Modal by itself.

An OIDC trust is a rule in your Workspace that says identity tokens from a
given issuer, with a given audience and set of claims, may act as a given
[Service User](/docs/guide/service-users). When a workload presents an identity
token for a trust, Modal verifies the token against the issuer's published
keys, checks it against the trust, and returns an access token.

The access token carries the permissions of the trust's Service User. Like any
Service User, it starts with no access to your
[Environments](/docs/guide/environments), so grant it a role only on the
Environments the workload needs.

## Create a trust

To create a trust in the Dashboard:

1. Go to your Workspace
   [OIDC trusts settings page](/settings/workspace-management/oidc)
2. Click **Create trust**
3. Fill in the fields described below
4. Submit the form and copy the trust ID, which starts with `ot-`. The trust ID
   is not a secret.

| Field              | Description                                                                                                     |
| ------------------ | --------------------------------------------------------------------------------------------------------------- |
| Name               | A label for the trust, unique within the Workspace.                                                             |
| Issuer URL         | Must match the token's `iss` claim exactly. It must be an `https` URL with no trailing slash.                   |
| Audience           | Must match the token's `aud` claim. Use a value specific to Modal rather than your platform's default audience. |
| Claim conditions   | Between 1 and 16 claims that the token must match exactly, such as `repository` = `acme/deploy`.                |
| Service user       | The Service User that the workload acts as. Select an existing one or create a new one.                         |
| Max session length | The lifetime of the access token. The default is 1 hour and the maximum is 12 hours.                            |

Only Workspace Owners and Workspace Managers can create trusts.

## Get an identity token

Request an identity token from your platform with the audience you set on the
trust. For example, in a GitHub Actions workflow:

```yaml
permissions:
  id-token: write

steps:
  - name: Get identity token
    run: |
      IDENTITY_TOKEN=$(
        curl -sS -H "Authorization: Bearer $ACTIONS_ID_TOKEN_REQUEST_TOKEN" \
          "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=https://modal.com/my-workspace" \
          | jq -r .value
      )
      echo "::add-mask::$IDENTITY_TOKEN"
      echo "IDENTITY_TOKEN=$IDENTITY_TOKEN" >> "$GITHUB_ENV"
```

On Kubernetes, mount a
[projected service account token](https://kubernetes.io/docs/tasks/configure-pod-container/configure-service-account/#serviceaccount-token-volume-projection)
with the same audience. The kubelet keeps the file up to date.

## Authenticate with Modal

There are two ways to use the SDK with OIDC.

### Using a token file

Point the SDK at a file that holds the identity token, and it will exchange
the token and renew the access token for you:

```bash
export MODAL_OIDC_TOKEN_FILE=/var/run/secrets/modal/token
export MODAL_OIDC_TRUST_ID=ot-12345abcd
```

The SDK reads the file again on each renewal, so the file must always contain a
valid identity token. This option works best on platforms that keep the file
up to date, like Kubernetes.

### Using an access token

Alternatively, you can exchange the identity token yourself. This is a
standard OIDC exchange:

```bash
curl -sS https://modal.com/api/oauth/token \
  -d grant_type=urn:ietf:params:oauth:grant-type:token-exchange \
  -d subject_token_type=urn:ietf:params:oauth:token-type:jwt \
  -d oidc_trust_id=ot-12345abcd \
  --data-urlencode subject_token="$IDENTITY_TOKEN"
```

The response contains the access token and its lifetime in seconds:

```json
{
  "access_token": "eyJ...",
  "issued_token_type": "urn:ietf:params:oauth:token-type:access_token",
  "token_type": "Bearer",
  "expires_in": 3600
}
```

Set the access token as an environment variable to use it with the Modal CLI
and the Python, JavaScript, and Go SDKs:

```bash
export MODAL_ACCESS_TOKEN=eyJ...
```

You can also pass the access token directly when creating a client:

<CodeTabs>
  {#snippet python()}

```python notest
import modal

client = modal.Client.from_access_token(access_token)
```

{/snippet}
{#snippet javascript()}

```javascript notest
import { ModalClient } from "modal";

const modal = new ModalClient({ accessToken });
```

{/snippet}
{#snippet go()}

```go notest
mc, err := modal.NewClientWithOptions(&modal.ClientParams{
	AccessToken: accessToken,
})
```

{/snippet} </CodeTabs>

The SDK does not renew an access token that you provide. Set the trust's max
session length to cover your longest job, or exchange a new identity token
before the access token expires.

## Revoke access

Deleting a trust immediately stops new exchanges, and access tokens that were
already issued stop working within about a minute. Deletion is irreversible.

To delete a trust in the Dashboard:

1. Go to the [OIDC trusts settings page](/settings/workspace-management/oidc)
2. Find the trust in the table
3. Open the row's menu and click **Delete trust**

Editing a trust's issuer, audience, or claim conditions only affects new
exchanges. Access tokens that were already issued remain valid until they
expire.

## Shared issuers

Some platforms sign tokens for all of their customers with a single issuer URL.
A trust on one of these issuers must include at least one claim condition that
identifies your account, organization, or project. Otherwise, the trust would
match other customers' workloads.

| Platform       | Issuer URL                                    | Claims that identify you                                                                                                                        |
| -------------- | --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| GitHub Actions | `https://token.actions.githubusercontent.com` | `repository`, `repository_id`, `repository_owner`, `repository_owner_id`                                                                        |
| GitLab         | `https://gitlab.com`                          | `sub`, `project_id`, `project_path`, `namespace_id`, `namespace_path`                                                                           |
| Buildkite      | `https://agent.buildkite.com`                 | `organization_id`, `organization_slug`, `pipeline_id`                                                                                           |
| HCP Terraform  | `https://app.terraform.io`                    | `sub`, `terraform_organization_id`, `terraform_organization_name`, `terraform_project_id`, `terraform_workspace_id`, `terraform_full_workspace` |
| Google         | `https://accounts.google.com`                 | `sub`, `email`, `hd`                                                                                                                            |
| Modal          | `https://oidc.modal.com`                      | `workspace_id`                                                                                                                                  |
