# OAuth Clients

<Callout variant="beta" />

OAuth 2.0 lets a service act in Modal on a user's behalf, such as deploying
Apps, invoking Functions, and creating Sandboxes. Users choose a Modal
Workspace and the Environments your service can access without having to
create and share a Modal API token.

For example, suppose you're building a workflow scheduler. A user deploys a
Function in their `staging` Environment and authorizes your scheduler to access
it. When a job is due, your backend invokes the Function on their behalf. The
user can inspect the run in their Modal dashboard, and standard usage charges
apply to their Workspace, without granting access to `production`.

To authenticate your own CI jobs and other workloads to Modal, see
[Using OIDC to authenticate to Modal](/docs/guide/oidc-trusts). If you need
a Modal Function or Sandbox to authenticate to an external service such as AWS,
see [Using OIDC to authenticate to external services](/docs/guide/oidc-integration).

## Key concepts

| Concept      | What it means                                                            |
| ------------ | ------------------------------------------------------------------------ |
| OAuth client | The service a user authorizes to access Modal.                           |
| Workspace    | The collection of Modal resources the user grants the service access to. |
| Environment  | Where the service can act within the Workspace, such as `staging`.       |
| Scope        | What the service can do, such as invoke Functions.                       |
| Grant        | One user's permission for a service to act in one Workspace.             |

## Who sets up the integration?

A Workspace Owner or Manager registers an OAuth client once in your Workspace
for your service.

Any [Workspace](/docs/guide/workspaces) member can delegate access to your
service.

## How permissions work

Your service requests **scopes** for the operations it needs. The user
chooses which [Environments](/docs/guide/environments) the service can access.
In each selected Environment, both the requested scopes and the user's
[roles](/docs/guide/rbac) must allow the operation.

| Scope             | What the service can do                                                        |
| ----------------- | ------------------------------------------------------------------------------ |
| `viewer`          | Read resources, such as App configuration and logs.                            |
| `function_invoke` | Look up, read, and invoke Functions without general access to other resources. |
| `contributor`     | Read and modify resources, including deploying Apps and invoking Functions.    |

A service must request at least one scope, and can request multiple scopes
separated by spaces.

For example, if a scheduler only needs to invoke a deployed Function,
`function_invoke` is sufficient. That scope applies to Functions throughout
the selected Environments.

## How to integrate

### 1. Generate a signing key

A client has no client secret. Instead, it signs its requests with an RSA
private key that only you hold, and Modal checks them against the public key
you register.

Generate a 3072-bit RSA key pair with OpenSSL:

```bash
openssl genrsa -out private-key.pem 3072
openssl rsa -in private-key.pem -pubout -out public-key.pem
```

The key must be at least 3072 bits. Modal rejects signatures from smaller
keys.

Keep `private-key.pem` secret, for example in your secrets manager. You will
register `public-key.pem` with Modal in the next step.

### 2. Register a client

<Callout variant="gated-feature">
OAuth client registration is available on the <a href="/pricing">Team and Enterprise plans</a>. Visit <a href="/settings/plans">Workspace settings</a> to upgrade.
</Callout>

To register a client in the Dashboard:

1. Go to your Workspace [OAuth clients settings page](/settings/oauth-clients)
2. Click **Register client**
3. Fill in the fields described below
4. Submit the form and copy the client ID, which starts with `oc-`. The client
   ID is not a secret.

| Field         | Description                                                                                             |
| ------------- | ------------------------------------------------------------------------------------------------------- |
| Name          | Shown to users when they approve your product.                                                          |
| Description   | Tells users what your product does with access to Modal.                                                |
| Redirect URIs | Up to 20 URLs that Modal may send users back to. Each must use `https`, or `http` for `localhost` only. |
| Signing key   | Your RSA public key. Paste the contents of `public-key.pem`, or give the URL of a JWKS endpoint.        |

With a JWKS endpoint, you can rotate keys without editing the client. Each key
in a hosted JWKS must have its `kid` set to its SHA-256
[JWK thumbprint](https://datatracker.ietf.org/doc/html/rfc7638).

### 3. Authorize a user

Generate a PKCE code verifier and a random `state` value, store both in the
user's session, and redirect the user to Modal:

```
https://modal.com/api/oauth/authorize
  ?response_type=code
  &client_id=oc-12345abcd
  &redirect_uri=https%3A%2F%2Fapp.example.com%2Fmodal%2Fcallback
  &code_challenge=<BASE64URL(SHA256(code_verifier))>
  &code_challenge_method=S256
  &scope=contributor
  &state=<state>
```

The `redirect_uri` must exactly match one of the client's redirect URIs,
`code_challenge_method` must be `S256`, and `scope` is required.

After the user approves, Modal redirects them to your redirect URI with a
`code` and your `state`:

```
https://app.example.com/modal/callback?code=<code>&state=<state>
```

Your callback handler at that redirect URI should check that `state` matches
the value stored in the user's session before continuing. If the user declines
or the request is invalid, the redirect has an `error` parameter, such as
`access_denied`, instead of a `code`.

### 4. Get a refresh token

From your backend callback handler, exchange the code within 60 seconds. This
is a standard OAuth token request that authenticates your client with a
[client assertion](#client-assertions):

```bash
curl -sS https://modal.com/api/oauth/token \
  -d grant_type=authorization_code \
  -d code="$CODE" \
  -d code_verifier="$CODE_VERIFIER" \
  -d client_id=oc-12345abcd \
  -d client_assertion_type=urn:ietf:params:oauth:client-assertion-type:jwt-bearer \
  -d client_assertion="$CLIENT_ASSERTION" \
  --data-urlencode redirect_uri=https://app.example.com/modal/callback
```

The response contains the refresh token and the Workspace that the user chose:

```json
{
  "refresh_token": "ak-...",
  "workspace_id": "ac-12345abcd",
  "workspace_name": "acme",
  "grant_id": "og-12345abcd"
}
```

Store the refresh token encrypted, alongside your record of the user. It is the
only credential you need to keep.

### 5. Authenticate with Modal

Create a client from the refresh token, your client ID, and your private key,
and the SDK will sign each request for you:

<CodeTabs>
  {#snippet python()}

```python notest
import modal

client = modal.Client.from_oauth_credentials(
    refresh_token,
    oauth_client_id="oc-12345abcd",
    oauth_jwt_key=private_key_pem,
)

app = modal.App.lookup("my-app", environment_name="staging", client=client)
sb = modal.Sandbox.create("echo", "hi", app=app, client=client)
```

{/snippet}
{#snippet javascript()}

```javascript notest
import { ModalClient } from "modal";

const modal = new ModalClient({
  oauthRefreshToken: refreshToken,
  oauthClientId: "oc-12345abcd",
  oauthJwtKey: privateKeyPem,
  environment: "staging",
});
```

{/snippet}
{#snippet go()}

```go notest
mc, err := modal.NewClientWithOptions(&modal.ClientParams{
	OAuthCredentials: &modal.OAuthCredentialsParams{
		RefreshToken: refreshToken,
		ClientID:     "oc-12345abcd",
		JWTKey:       privateKeyPEM,
	},
	Environment: "staging",
})
```

{/snippet} </CodeTabs>

Target an Environment that the user authorized for your client. The Python SDK
requires the `modal[oauth]` extra.

Alternatively, set the same values as environment variables:

```bash
export MODAL_OAUTH_REFRESH_TOKEN=ak-...
export MODAL_OAUTH_CLIENT_ID=oc-12345abcd
export MODAL_OAUTH_JWT_KEY="$(cat private-key.pem)"
```

## Client assertions

A client assertion is a JWT that you sign with your private key. The SDKs
create one for each request, so you only need to create one yourself when you
call the token and revoke endpoints.

| Field          | Requirement                                                                             |
| -------------- | --------------------------------------------------------------------------------------- |
| `alg` (header) | `RS256` or `PS256`.                                                                     |
| `kid` (header) | The [JWK thumbprint](https://datatracker.ietf.org/doc/html/rfc7638) of the signing key. |
| `iss`, `sub`   | Your client ID.                                                                         |
| `aud`          | `https://modal.com/api/oauth/token`, for every endpoint.                                |
| `iat`, `exp`   | At most 5 minutes apart.                                                                |
| `jti`          | A unique value for each assertion.                                                      |

For example, with [joserfc](https://jose.authlib.org/) in Python:

```python notest
import time
import uuid

from joserfc import jwt
from joserfc.jwk import RSAKey

key = RSAKey.import_key(private_key_pem)
now = int(time.time())
client_assertion = jwt.encode(
    {"alg": "RS256", "kid": key.thumbprint()},
    {
        "iss": "oc-12345abcd",
        "sub": "oc-12345abcd",
        "aud": "https://modal.com/api/oauth/token",
        "iat": now,
        "exp": now + 60,
        "jti": str(uuid.uuid4()),
    },
    key,
)
```

## Manage or revoke access

A grant expires 365 days after the user last approved it, and stops working if
the user leaves the Workspace. Once a grant has ended, send the user through the
authorization flow again to get a new refresh token.

Users can manage Environments or revoke a grant at any time from
[Profile settings](/settings/profile) under **External connections**.

When a user disconnects Modal from your product, revoke the refresh token.
This ends the grant:

```bash
curl -sS https://modal.com/api/oauth/revoke \
  -d token="$REFRESH_TOKEN" \
  -d token_type_hint=refresh_token \
  -d client_id=oc-12345abcd \
  -d client_assertion_type=urn:ietf:params:oauth:client-assertion-type:jwt-bearer \
  -d client_assertion="$CLIENT_ASSERTION"
```
