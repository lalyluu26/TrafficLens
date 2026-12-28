# Role-Based Access Control (RBAC)

Role-Based Access Control (RBAC) gives Workspace administrators more granular control over who can access and modify resources. RBAC is available on all plans.

This is especially useful for protecting production while allowing broader access to development and staging.

Modal's RBAC system operates at two levels:

* **Workspace Roles** control overall Workspace permissions.
* **Environment Roles** control access to individual Environments.

## Workspace Roles

Modal [Workspaces](/docs/guide/workspaces) organize Apps and other resources for a group of users. [Workspace Roles](/docs/guide/workspace-roles) determine what users can do across the Workspace, such as creating Environments or viewing invoices.

New members start with **Member** unless you choose a [custom default role](/docs/guide/workspace-roles#default-role-for-new-members).

Permissions from direct and group assignments add up. For example, suppose a developer has **Viewer** access in a restricted production Environment. If they join a group with **Billing viewer**, they can also view invoices. They still can't deploy to production.

**Owners** and **Managers** can administer the Workspace and always have **Contributor** access in every Environment. Only Owners can grant or revoke the **Owner** role.

## Environment Roles

Modal [Environments](/docs/guide/environments) isolate Modal Apps and other resources from one another within a Workspace.

Every Environment has three Environment Roles that determine access to it:

* **Contributor** — Full read and write access to the Environment. Workspace Owners and Managers always have Contributor access.
* **Viewer** — Read-only access to both data and metadata for resources in the Environment, such as dashboards, logs, metrics, App and Function configuration, and Volume contents.
* **No Access** — No read or write access to the Environment.

Workspace Members default to **Contributor** in regular Environments. In a **Restricted** Environment, Members other than Workspace Owners and Managers use the Environment's default member Role, which can be **Contributor**, **Viewer**, or **No Access**. Workspace Owners and Managers always have **Contributor** access.

You can assign a **Contributor**, **Viewer**, or **No Access** Role to a Workspace Member in a Restricted Environment directly or through a [user group](/docs/guide/user-groups). Direct and group Roles take precedence over the default. If a Member has multiple direct or group Roles, the most permissive Role applies: **Contributor**, then **Viewer**, then **No Access**.

Service users do not use the member default: they default to **No Access** in every Environment and must be assigned a Role for each Environment they need.

## Setting up Restricted Environments

Create and manage Restricted Environments from [Environment settings](/settings/workspace-management/environments/all).

You can also create a Restricted Environment with [`modal environment create --restricted NAME`](/docs/cli/latest/environment#modal-environment-create).

Changing the default updates access only for Members who use it. Roles assigned directly to Members, group Roles, and service-user Roles are unchanged.

### Default access by actor

| Workspace Role               | Unrestricted Environment Default | Restricted with Contributor default | Restricted with Viewer default | Restricted with No Access default |
| ---------------------------- | -------------------------------- | ----------------------------------- | ------------------------------ | --------------------------------- |
| Workspace Owner              | Contributor                      | Contributor                         | Contributor                    | Contributor                       |
| Workspace Manager            | Contributor                      | Contributor                         | Contributor                    | Contributor                       |
| Workspace Member             | Contributor                      | Contributor                         | Viewer                         | No Access                         |
| Service user / service token | No Access                        | No Access                           | No Access                      | No Access                         |

Workspace Members can only be assigned an Environment Role in Restricted Environments. Service users can be given a Role on **any** Environment — Restricted or not — from the [service users settings](/settings/workspace-management/service-users) or an Environment's Roles.

### No Access and Workspace defaults

Environments where a Member has **No Access** are omitted from Environment listings and selectors. Attempts to access the Environment directly are rejected.

A Restricted Environment with a **No Access** default can still be the Workspace's default Environment. Modal does not automatically choose another accessible Environment. Operations that use an inaccessible default fail, so the Member must explicitly select an Environment they can access.

## Service users and service tokens

[Service users](/docs/guide/service-users) are programmatic identities authenticated with API tokens. They are useful for CI/CD pipelines, deployment bots, and other machine-to-machine communication needs.

[Environment Roles](#environment-roles) control which Environments a service user can access. To let a service user do something at the Workspace level, such as generate billing reports, assign it a [Workspace Role](/docs/guide/workspace-roles). Service users cannot be Managers or Owners.

| Use case                                     | Recommended identity                               | How access works                                                                                                                        |
| -------------------------------------------- | -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Interactive development or manual management | Human user                                         | Access is based on the user's Workspace Role, plus any Environment Role for restricted Environments                                     |
| Automation in CI/CD or deployment workflows  | Service user authenticated with a service token    | Access is based on the service user's Environment Roles, plus any Workspace Roles assigned to it                                        |
| Deploying to an Environment                  | Human user or service user with Contributor access | Deploying requires **Contributor** access to the target Environment; grant the service user that Role on each Environment it deploys to |

This makes service users the recommended way to let automation deploy to a specific Environment without granting broad Workspace permissions.

## Cross-Environment access

Code running in a [Function](/docs/guide/apps) or [Server](/docs/guide/servers) can access other Modal objects, such as reading a Volume, writing to a Dict, or calling another Function. By default, these objects come from the Environment the code is running in. Passing `environment_name` explicitly, for example `modal.Volume.from_name("model-weights", environment_name="prod")`, can allow code to reach into a different one. For more detail, see [Cross-Environment Lookups](/docs/guide/environments#cross-environment-lookups).

Restricted Environments limit this access in both directions:

* Code running in a restricted Environment can only access objects in its own Environment.
* Code running in any other Environment cannot access objects in a restricted Environment.

An attempt to access an object across a restricted Environment boundary fails with a permission error. Access between two unrestricted Environments, and access within a single Environment, is allowed.

| Code runs in | Accesses an object in | Result  |
| ------------ | --------------------- | ------- |
| Unrestricted | Unrestricted          | Allowed |
| Unrestricted | Restricted            | Denied  |
| Restricted   | Unrestricted          | Denied  |
| Restricted   | Restricted            | Denied  |

These rules are separate from your own access. You still deploy to and manage Environments through your user or service user [Environment Role](#environment-roles). Functions that set [`restrict_modal_access=True`](/docs/guide/restricted-access) cannot access other Modal resources at all, so these rules do not apply to them.

## Proxy Tokens

HTTP interfaces on [Endpoints](/docs/guide/endpoints), [Servers](/docs/guide/servers), and [Web Functions](/docs/guide/webhooks) can be protected with [Proxy Tokens](/docs/guide/webhook-proxy-auth), which authenticate inbound HTTP requests before they reach your containers.

On workspaces with RBAC enabled, Proxy Tokens are **scoped** — each token is explicitly associated with one or more Environments, and will only be accepted for endpoints deployed in those Environments. This prevents a token intended for a staging endpoint from being used to call a production one.

### Creating a scoped proxy token

1. Navigate to **Settings → Proxy Tokens** and click **New Token**.
2. Copy the token ID and secret — the secret is only shown once.
3. You will be prompted to select the Environments this token should be valid for.
4. Use the **Manage Environments** button on any existing scoped token to update its Environment associations. Changes take effect immediately, so removing an Environment will instantly revoke access for any clients using that token to call endpoints in that Environment.

Alternatively, you can create and manage Proxy Tokens via the [CLI](/docs/cli/latest/workspace#modal-workspace-proxy-tokens) or [Python SDK](/docs/sdk/py/latest/Workspace#proxy_tokens).

### Scoped vs. workspace-wide tokens

| Token type     | Who gets it                  | Valid for                                                  |
| -------------- | ---------------------------- | ---------------------------------------------------------- |
| Scoped         | Workspaces with RBAC enabled | Only the Environments explicitly associated with the token |
| Workspace-wide | Workspaces without RBAC      | Any Web Function in the workspace                          |

Existing workspace-wide tokens continue to work as-is. New tokens created on workspaces with RBAC enabled are scoped by default.

If RBAC is disabled on a workspace, scoped tokens fall back to workspace-wide access.

## Protecting production secrets with restricted Environments

A common RBAC setup is to place production secrets in a restricted production Environment and grant **Contributor** access only to the human users and service users that should be allowed to deploy or manage production.

| Scenario                                                                       | Result  |
| ------------------------------------------------------------------------------ | ------- |
| Developer in `dev` tries to edit a secret in restricted `prod`                 | Denied  |
| CI service user with Contributor access to restricted `prod` deploys to `prod` | Allowed |
| Function running in `prod` reads a secret in `prod`                            | Allowed |
| Function running in `prod` accesses objects in unrestricted `test`             | Denied  |

This setup lets you keep development and testing more open while protecting production resources, including secrets, from accidental or unauthorized access.

## Common access patterns

| Pattern                                                                       | Allowed?                     | Notes                                                                                       |
| ----------------------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------- |
| Workspace Member views logs in a Restricted Environment                       | If Viewer or Contributor     | A Member whose effective Role is No Access cannot discover the Environment                  |
| Workspace Member deploys to a Restricted Environment                          | If Contributor               | Contributor access is required to deploy or modify resources                                |
| Workspace Owner or Manager deploys to a Restricted Environment                | Yes                          | Owners and Managers automatically have Contributor access                                   |
| Service user deploys to a Restricted Environment                              | Yes, if assigned Contributor | Service users have No Access by default and must be assigned Contributor to deploy          |
| Function running in `dev` reads a Secret in Restricted `prod`                 | No                           | Cross-Environment access into a Restricted Environment is denied                            |
| Function running in Restricted `prod` accesses objects in unrestricted `test` | No                           | Cross-Environment access out of a Restricted Environment is denied                          |
| User views dashboards or App details in a Restricted Environment              | If Viewer or Contributor     | Viewer access includes read-only views such as dashboards, logs, metrics, and configuration |
| Function accesses resources in its own Environment                            | Yes                          | Same-Environment access is unaffected by cross-Environment restrictions                     |
| Scoped proxy token used on a Web Function in an associated Environment        | Yes                          | Token must be explicitly associated with the target Environment                             |
| Scoped proxy token used on a Web Function in a non-associated Environment     | No                           | Token is not valid for Environments it has not been associated with                         |

## FAQ

**Can I make Environments completely private?**

Yes. Set a Restricted Environment's default member Role to **No Access**, then assign **Viewer** or **Contributor** only to the Workspace Members and service users who need it. Other Members cannot discover the Environment. Workspace Owners and Managers always retain **Contributor** access.

**How do service tokens work with restricted Environments?**

Service tokens authenticate service users. Service users default to **No Access** on every Environment, restricted or not, and cannot read or write to an Environment until you assign them the **Viewer** or **Contributor** Role. This lets automated systems and CI/CD pipelines deploy and manage production without granting broad Workspace permissions.

**Can code running in a restricted Environment access other Environments?**

No. A restricted Environment blocks cross-Environment access both **into** and **out of** it.
