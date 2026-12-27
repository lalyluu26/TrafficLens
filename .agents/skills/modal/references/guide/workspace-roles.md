# Workspace Roles

Workspace Roles grant permissions across a Workspace.
[Environment Roles](/docs/guide/rbac#environment-roles) control access to
individual Environments.

## Prerequisites

Owners and Managers can create and edit custom roles and assign Workspace
Roles. Only Owners can grant or revoke the **Owner** role.

<span id="what-each-role-can-do" class="scroll-mt-20"></span>

## Permissions

You can add or remove any of these permissions in a [custom role](#custom-roles).
For example, you can create a role with all **Member** permissions except
**Manage own environments**.

The table lists the [built-in roles](#built-in-roles) that grant each permission.

| Permission                                                                                                                                                                                                                                        | Built-in roles                 |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| **View billing** — View Workspace [billing](/docs/guide/billing), invoices, and credits.                                                                                                                                                          | Billing viewer, Manager, Owner |
| **Manage billing** — Change the plan and payment methods, buy credits, and set the Workspace budget and spend limits. Includes **View billing**.                                                                                                  | Manager, Owner                 |
| **View audit logs** — Read the Workspace's [audit logs](/docs/guide/audit-logs).                                                                                                                                                                  | Manager, Owner                 |
| **Manage own service users** — Create [service users](/docs/guide/service-users) and manage the ones you created, including their roles in Environments you can write to.                                                                         | Member, Manager, Owner         |
| **Manage own environments** — Create [Environments](/docs/guide/environments). For Environments you created, you can [restrict access](/docs/guide/rbac#setting-up-restricted-environments), change settings, budgets, and roles, or delete them. | Member, Manager, Owner         |
| **Manage proxy auth tokens** — Create, update, and delete [proxy auth tokens](/docs/guide/webhook-proxy-auth) and choose which Environments they apply to.                                                                                        | Member, Manager, Owner         |
| **Manage custom domains** — Add and remove [custom domains](/docs/guide/webhook-urls#custom-domains).                                                                                                                                             | Member, Manager, Owner         |

Some permissions, such as **Manage custom domains**, also depend on your plan.

Service users can use permissions through the SDK or CLI, but can't sign in
to the dashboard. For [billing reports](/docs/guide/billing#generating-billing-reports),
grant **Billing viewer** or a custom role with **View billing**. **Manage
billing** and **Manage custom domains** require dashboard access.

## Built-in roles

Modal maintains the built-in roles. You can't edit them.

* **Member** is the default for new users unless you choose a custom role.
  Users, service users, and groups can hold it.
* **Billing viewer** grants read-only access to Workspace billing. Users,
  service users, and groups can hold it.
* **Manager** grants all the permissions above and lets users and groups
  administer the Workspace.
* **Owner** also lets you grant and revoke the Owner role. Only users can
  hold it.

A user can hold **Owner** or **Manager** directly, but not both.

## Custom roles

A Workspace can have up to 10 custom roles. Each can grant any combination
of permissions, including none. Changes apply immediately to everyone who
holds the role.

To create a custom role, open
[Roles settings](/settings/access-controls/workspace), select
**Create workspace role**, choose the permissions you want the role to grant,
and select **Create role**. You can also select any built-in or custom role in
Roles settings to see which permissions it has.

For example, on the Enterprise plan you can create an **Audit log viewer**
role with only **View audit logs** selected. This lets an auditor read
[audit logs](/docs/guide/audit-logs) without becoming a Manager.

<Collapsible title="Example: Audit log viewer in Roles settings">

![Create workspace role form with only View audit logs selected for Audit log viewer](/assets/docs/workspace-roles-create-custom-role.png)

</Collapsible>

### Default role for new members

In [Roles settings](/settings/access-controls/workspace), you can set
**Default role for new members** to **Member** or a custom role. Existing
members keep their roles.

For example, to limit who can create Environments, choose a custom default
role without **Manage own environments**. Check that new members don't
receive that permission through a group or another direct role.

New permissions are off by default for custom roles. If a new permission
covers something Members could already do, Modal adds it to **Member** and
all custom roles to preserve access. You can remove it from any custom role.

### Actions not yet controlled by permissions

Some Workspace actions don't have a permission toggle yet, so custom roles can't
grant or remove them. Modal will add permissions for more of these over time.

**Allowed for every user in the Workspace** (even with no permissions
selected):

* Create personal API tokens.
* View the Workspace plan, default Environment, resource usage, metrics, and
  limits.
* List Environments they can access and view costs for Apps, Endpoints, and
  Sandboxes in those Environments.

**Limited to Owners and Managers** (even with every permission selected):

* Manage all Environments and service users, including ones created by others.
* Create and delete [Proxies](/docs/guide/proxy-ips) and change their IP
  addresses.
* Invite and remove members, assign roles, and manage
  [user groups](/docs/guide/user-groups).
* Change Workspace settings, webhooks, integrations, SSO, and SCIM, depending on
  the plan.

## How roles combine

* Roles are additive: users get all permissions from their direct and group
  roles. To withhold a permission, make sure none of a user's direct or group
  roles grant it.
* Every user needs at least one direct role. Assign a replacement before
  removing the last one.
* Deleting a custom role removes it from all assignees. Users left without a
  direct role get the Workspace's default role. You can't delete the default
  role.
