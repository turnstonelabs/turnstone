# MCP authentication and OAuth setup

Turnstone supports **per-(user, MCP server) OAuth 2.1 + PKCE** delegation so each Turnstone user authorizes a remote MCP server with their own identity, rather than sharing a single bearer token across the deployment. This is the right shape for MCP servers that expose user-specific data (a personal CRM, an email inbox, a calendar) and for MCP servers that want per-user audit attribution.

Per-user OAuth is opt-in per `mcp_servers` row. Local-auth Turnstone installs with no `oauth_user` rows exercise zero new code paths — the entire feature is dark by default.

> **Note**: This is a separate authorization layer from Turnstone's own user authentication. A user who logs into Turnstone with a local username + password can still authorize a per-server OAuth MCP server. OIDC SSO and per-server OAuth are orthogonal.

Docker deployments use one [shared authentication config](docker.md#shared-bootstrap-config)
for MCP OAuth, SSO, and model delegation. Enable the features you need in that
file; each server's authorization mode is selected separately in the admin UI.

---

## When to use which `auth_type`

The MCP server admin form exposes four authorization modes ("Multitenant Authorization"). Choose the transport first:

| Choice | Transport | Identity and setup |
|---|---|---|
| `none` — no authorization | Streamable HTTP or stdio | An open server or one protected by the deployment's network/process access controls. |
| `static` — static headers | Streamable HTTP | One shared identity for everyone using the server. Configure its headers, such as `Authorization: Bearer <token>`. No per-user consent or OAuth bootstrap is needed. |
| `oauth_user` — per-user OAuth | Streamable HTTP | Each user connects their own account in the browser. Requires the shared encryption key, HTTPS callback origin, and provider client registration below. Local Turnstone login is sufficient. |
| `oauth_obo` — sign-in passthrough | Streamable HTTP | Uses each user's organization sign-in and delegated permissions. Requires OIDC credential capture and an Entra/RFC 8693 grant profile; see the dedicated section below. |
| Server-owned authentication | stdio | Run the server's own login flow or supply its documented credentials/configuration to the child process. Use `none` in Turnstone; HTTP OAuth settings do not authenticate a stdio subprocess. |

For stdio, credentials and any persisted login state must be available on every
node that launches the process. A shared process login does not become a
separate identity for each Turnstone user.

Switching `auth_type` away from `oauth_user` / `oauth_obo` **deletes** that server's per-user rows (consents / minted cache) — see the transition table below. Switching back later starts clean: users re-consent (or re-mint) on next use. The admin **bulk-revoke** / **flush cache** affordance clears rows without an auth-type change.

---

## Prerequisites for `auth_type=oauth_user`

1. **Encryption key**. Tokens are stored encrypted with Fernet. Set `[security] mcp_token_encryption_key` in `config.toml` (Turnstone won't start with an `oauth_user` row configured but no key installed). Follow the [shared keyring and rotation procedure](oauth-storage.md#key-rotation) for every console and node that uses the database.

2. **MCP server publishes RFC 9728 PRM and RFC 8414 AS metadata** *or* you configure the AS URL override on the server row. PKCE S256 is mandatory; Turnstone refuses to connect to authorization servers that don't advertise `code_challenge_methods_supported: ["S256"]`.

3. **OAuth client registration**. Two paths:
   - **Pre-registered** (most common): you create an OAuth client at the authorization server (manually, via admin console, or via Terraform), then paste the `client_id` / `client_secret` into the Turnstone admin form.
   - **Dynamic client registration** (RFC 7591): if the AS supports it and you select that mode in the admin form, Turnstone registers a client at first use and persists the `client_id` automatically.

   For Keycloak dynamic registration, the configured scopes must be permitted by the realm's
   **Allowed Client Scopes** registration policy. Even `openid` can cause a registration HTTP 400
   when that policy does not allow it. Leave scopes empty to omit the registration `scope` and use
   the realm's default client scopes, or configure the policy to permit the scopes you need.

4. **Public callback origin**. Set `[oidc] redirect_base` to the dashboard's
   HTTPS origin, even when users log in with local usernames and passwords.
   Register exactly `https://your-turnstone-host/v1/api/mcp/oauth/callback` at
   the authorization server. Setting only `redirect_base` does not enable SSO.

## Remote Docker setup

1. Make the dashboard reachable at its final HTTPS address, for example
   `https://turnstone.example.com`. Configure DNS and a trusted certificate at
   Caddy or your reverse proxy; proxy the callback path to the **console** along
   with the rest of the dashboard. Verify that users can open that address and
   sign in. An internal name such as `http://console:8090` is not the callback
   origin. See [Docker deployment](docker.md) and [TLS](tls.md).
2. Enable the [shared bootstrap config](docker.md#shared-bootstrap-config),
   either through `run.sh`'s optional prompt or the shipped Compose overlay.
   Its minimal contents are:

   ```toml
   [security]
   mcp_token_encryption_key = "<one generated Fernet key, shared by console and all nodes>"

   [oidc]
   redirect_base = "https://turnstone.example.com"
   ```

   Keep the key in this file only. Use the generator in the Docker guide rather
   than copying the placeholder. Recreate the console and every active node
   when adding the mount; later TOML edits need a restart of those services.
   The admin Settings tab cannot distribute this key.
3. Register an OAuth client with the MCP provider. Set its callback URL to
   **`https://turnstone.example.com/v1/api/mcp/oauth/callback`** (including any
   explicit port in your origin). This is different from Turnstone's OIDC
   sign-in callback. The GitHub example below gives the provider fields.
4. In **MCP Servers → Add Server**, choose **Streamable HTTP** and **Per-user
   OAuth2.1**. Enter the server URL and provider client details, then save.
5. Each user connects their own account. An admin can choose **connect** in
   that server row's action menu; users also receive an inline **Connect** card
   when a tool needs authorization. Complete the provider's browser consent,
   then retry the tool. An admin's consent authorizes only that admin.

Scheduled work and Discord/Slack conversations cannot complete browser consent
inside the run. The user whose Turnstone identity owns the run must connect
through the web UI first; channel users need their linked Turnstone identity.
See [headless OAuth operation](operations/mcp-oauth-headless.md).

### GitHub remote MCP example

Use **`https://api.githubcopilot.com/mcp/`** as the Server URL. Register a
dedicated GitHub App or OAuth App for this Turnstone deployment and select
**Pre-registered** in Turnstone. GitHub's remote MCP server does not support
dynamic client registration. Both app types use a client ID and client secret;
use the app's **Client ID**, not a GitHub App's numeric App ID.
See GitHub's [host integration guide](https://github.com/github/github-mcp-server/blob/main/docs/host-integration.md).

| Turnstone field | Value |
|---|---|
| Transport | Streamable HTTP |
| Server URL | `https://api.githubcopilot.com/mcp/` |
| Multitenant Authorization | Per-user OAuth2.1 (`oauth_user`) |
| Client Registration | Pre-registered |
| Client ID / Client Secret | From your dedicated GitHub App or OAuth App |
| Authorization Server URL | Leave blank for metadata discovery |
| Scopes | Choose for your app type and required tools, as described below |

Set the app's callback to
`https://turnstone.example.com/v1/api/mcp/oauth/callback`. The client secret
belongs in Turnstone's encrypted, write-only **Client Secret** field, not in
static headers. Current discovery handles GitHub's path-bearing metadata;
the old manual Authorization Server URL workaround is not required. Older
installations should upgrade the console and nodes to include
[#1083](https://github.com/turnstonelabs/turnstone/pull/1083), which also requests
JSON from GitHub's token endpoint.

For a **GitHub App**, configure the app's repository/organization permissions
and installation access for the tools you intend to use. Leave Turnstone's
Scopes field empty: GitHub App user tokens use the intersection of app and
user permissions, rather than OAuth App scopes. Organization installation or
approval may be required. See [GitHub App user access tokens](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/generating-a-user-access-token-for-a-github-app).

For an **OAuth App**, enter space-separated scopes appropriate to the tools:
for example, `read:org` for organization membership, or `repo` for private
repository operations. `repo` includes write access; it is not a read-only
scope. Do not copy a broad scope list for a read-only use case. Consult
[GitHub's scope reference](https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/scopes-for-oauth-apps)
and your organization's app-access policy.

**PAT fallback:** select **Static headers** with the same remote Server URL
and set `Authorization: Bearer <your PAT>`. Choose the PAT's repository access
and permissions for the intended tools. This avoids OAuth setup, but every
Turnstone user who can use that MCP server acts as the PAT's owner; it is a
shared credential. GitHub documents PAT support in its
[host integration guide](https://github.com/github/github-mcp-server/blob/main/docs/host-integration.md).

---

## Configuration

### Per-server fields (admin UI)

| Field | Required | Description |
|---|---|---|
| Server URL | Yes | The MCP server's `streamable-http` base URL. For `oauth_user` and `oauth_obo` rows it is stored in canonical form (lower-case scheme and host, default port dropped, a root-only trailing slash dropped, the path otherwise kept exactly as typed) and that value is the RFC 8707 `resource=` sent on every authorize and token request. A fragment or embedded credentials is rejected at save; a row stored before that check keeps working, with both stripped from the identifier at use. |
| Multitenant Authorization | Yes | `none` / `static` / `oauth_user` / `oauth_obo`; choose according to transport and identity needs above. |
| Authorization Server URL | No | Override for RFC 9728 PRM discovery. Set when your AS endpoint differs from the MCP server URL (e.g., corporate AS protecting a third-party MCP). When unset, Turnstone fetches the server's protected-resource metadata from the RFC 9728 path-specific location first and the origin-level location second, and follows one `WWW-Authenticate` `resource_metadata` challenge per location. Each document must declare the identifier its own URL was derived from — the canonical Server URL at the path-specific location, the bare origin at the origin-level one — so a server that publishes only at the origin while declaring its path-bearing URL needs this override instead. Authorization-server metadata is then tried at the locations MCP lists (RFC 8414 inserted, OpenID Connect inserted, OpenID Connect appended) followed by an appended-form RFC 8414 compatibility probe, and a location wins only after its whole document validates. A document whose `issuer` is not identical to the one requested is skipped — a trailing slash makes it a different identifier, so set this field to the exact spelling the AS publishes; a templated issuer (`{tenantid}`) is accepted and logged. An issuer with a query string or fragment is refused. The resolved issuer is cached on the row and moves only when this field or the Server URL changes, or when a value stored by an earlier version is refused on its text alone (an IP-literal host, or a bare `localhost` host for a remote server), which is dropped and discovered again; while its host fails to resolve, or resolves to a refused address, connecting and refreshing fail instead of rediscovering. A stored refresh token is only ever sent to the authorization server that issued it, compared exactly: a grant recorded before 1.8.2 with a templated issuer is asked to connect again. A refresh that finishes or fails after the user consented again neither overwrites nor removes the new grant. Changing this field also purges the server's per-user grants and pending sign-ins — the stored refresh tokens were issued by the previous authorization server — and, for a server that registers its client dynamically (before or after the save), drops that client's id and secret so it registers again at the new authorization server; an id the same save sets is kept. A Server URL change does the same. |
| Client Registration | Yes (oauth_user) | `preregistered`, or `dcr` to register a client at the authorization server on first use (RFC 7591). Other values are refused. |
| Client ID | Yes (preregistered) | OAuth 2.0 client ID. Stored unencrypted. |
| Client Secret | Optional (write-only) | OAuth 2.0 client secret (confidential client). Encrypted at rest. Written but never re-read by the API; field stays masked. |
| Scopes | No | Space-separated default scope set requested at the authorize endpoint. Per-tool step-up may union additional scopes from a server's `insufficient_scope` response. |
| Audience | No | The `audience=` parameter some authorization servers use instead of RFC 8707 `resource=` (which always carries the canonical Server URL). Defaults to the Server URL as stored. A returned JWT's `aud` claim is accepted if it matches either value. |

### MCP servers on a private network

Discovery refuses private and internal addresses by default, so an MCP
server at `https://mcp.internal.example/mcp` fails at the first
protected-resource metadata fetch. Enable **`mcp.oauth_allow_private_network`**
(console Settings → MCP) to allow it. The opt-in is deliberately narrow:

- it applies to what you typed on the server row — the **Server URL** that
  metadata locations are derived from, and the **Authorization Server URL**
  override;
- an authorization server named by a document Turnstone fetched is still
  refused when it is private, so a remote MCP server can never point your
  deployment at your internal network. A fully internal deployment therefore
  sets the Authorization Server URL override rather than relying on the MCP
  server's metadata to name it;
- cloud metadata endpoints and link-local, multicast and reserved addresses
  stay refused with the setting on;
- the `https://` requirement is unchanged. Per-user bearer tokens must not
  transit cleartext, so an internal server needs a certificate the deployment
  trusts — a local CA in the container trust store, or a TLS sidecar in front
  of the MCP server.

The shared URL guards also refuse IPv4 `0.0.0.0/8` and the IPv6 documentation
ranges `2001:db8::/32` and `3fff::/20`, regardless of the Python version or
private-network setting. Local-use NAT64 addresses in `64:ff9b:1::/48` can
encode different destinations depending on the gateway's prefix length. If
any nonzero decoding reaches a refused range, the address is refused. This
also refuses a local-use NAT64 wrapper of a **public IPv4 destination** when
another valid layout reaches a refused range. For example,
`64:ff9b:1::5db8:d822` and `64:ff9b:1:abcd::5db8:d822` both embed the public
destination `93.184.216.34`, but another layout reaches `0.0.0.93`. An
IPv6-only deployment using these local-use layouts loses access to affected
IPv4-only sites through the URL guards; the private-network setting cannot
restore it. The standard `64:ff9b::/96` DNS64 prefix has a single layout and
continues to admit public IPv4 destinations.

The setting is read per attempt, so flipping it takes effect on the next
discovery with no restart. It is deployment-wide: it relaxes the address
check for every `oauth_user` row, including a third-party server whose
hostname happens to resolve to an internal address of yours. Enable it when
you trust every OAuth MCP server configured on the deployment.

Nodes learn the new value through a best-effort config-reload fan-out. A node
that missed it — registered late, or unreachable at the time — keeps the old
value until it restarts, and its refusals will name a setting the console
already shows as enabled. Restart that node, or re-save the setting once it is
reachable.

### Encryption key

MCP tokens and client secrets use the deployment keyring shared with model
authentication. See [Shared OAuth storage](oauth-storage.md) for configuration,
backup, rotation, and credential lifecycle. The existing
`[security] mcp_token_encryption_key` / `mcp_token_encryption_keys` names remain
unchanged and are read only from `config.toml`.

---

## `auth_type=oauth_obo` — single-credential sign-in passthrough

Where `oauth_user` makes each user complete a **separate** browser consent per MCP server, `oauth_obo` reuses the user's Turnstone **org sign-in** (OIDC). Turnstone captures one refresh credential per user at login and, on each tool call, mints a short-lived access token scoped to that server's audience. There is no per-server connect step, and one credential covers every `oauth_obo` server. This is the right shape when your identity provider already governs who may reach each backend (an Entra tenant with Entra-protected MCP servers; a Keycloak realm with token exchange).

Access is governed **downstream** by the IdP: a user can only mint a token for a server their delegated permissions allow. Removing that grant at the IdP cuts the user off regardless of their Turnstone state.

### Deployment configuration (`[oidc]` in `config.toml`)

`oauth_obo` requires OIDC SSO to be configured (it is the credential source), plus:

```toml
[oidc]
# ... your existing issuer / client_id / client_secret ...
capture_user_credential = true          # persist the IdP refresh token at login
obo_grant_profile = "entra"             # "entra" | "rfc8693" — how tokens are minted
```

For Docker, edit the existing `[oidc]` section in the
[shared config](docker.md#shared-bootstrap-config), retaining its encryption
key. Complete [OIDC provider setup](oidc.md), grant the downstream permissions
below, then restart the console and active nodes. Users must sign in again
after capture is enabled to store a refresh credential. OIDC login and
per-server MCP OAuth have separate callback URLs; OBO uses the OIDC login
callback and has no per-server browser consent step.

- **`capture_user_credential`** (default `false`): when enabled, Turnstone appends `offline_access` to the login scopes and stores the returned refresh token, encrypted with the same `[security] mcp_token_encryption_key` as `oauth_user` tokens. **The encryption key is required** — Turnstone refuses to start with an `oauth_obo` row (or capture enabled) and no key.
- **`obo_grant_profile`** picks the mint mechanism (the IdP determines which one is valid; this is deployment-wide, not per-server):
  - **`entra`** — redeems the user's refresh token directly for a token scoped to `<audience>/.default`. `oauth_scopes` on the server row is **not used** (the admin form rejects it under this profile).
  - **`rfc8693`** — a refresh grant for a subject token, then an RFC 8693 token exchange for the server audience. Per-server `oauth_scopes` **are** sent on the exchange (some IdPs require the audience scope explicitly).

### Adding an `oauth_obo` server

In the admin MCP form, choose **Sign-in passthrough** and set **Audience** (required — the downstream resource the token is minted for, e.g. `api://<app-id>` on Entra or the client id on Keycloak). The client-id / secret / registration fields do not apply and are hidden.

`oauth_obo` servers are accepted only when **OIDC sign-in is configured and enabled** and `[oidc] obo_grant_profile` is a valid profile — the write is rejected otherwise, since a row that can never mint would surface to users as a permanent "please retry" that never heals.

### Identity-provider setup

**Entra (`obo_grant_profile = "entra"`):**
1. Turnstone's app registration must hold **delegated permissions** to each MCP server's exposed API, with **admin consent granted** (or the MCP app listed in Turnstone's `preAuthorizedApplications`).
2. Set the server row's Audience to the MCP app's Application ID URI (`api://<guid>`).
3. **Gotcha (verified):** admin-consent issued *immediately* after creating the app/service principal can silently skip a not-yet-propagated resource — the only symptom is `AADSTS65001` at mint time. Verify the delegated grant landed (`az ad app permission list-grants` / the portal's *API permissions* blade shows *Granted*), or grant it explicitly per resource. A missing grant surfaces in Turnstone as a re-login prompt on the affected server (same rail as a revoked credential), and the `mcp_server.oauth.obo_mint_rejected` log line carries the raw `AADSTS…` text.

**Keycloak / RFC 8693 (`obo_grant_profile = "rfc8693"`):**
1. Enable **standard token exchange** on Turnstone's client.
2. Grant the audience: add an audience client scope for each MCP client and attach it to Turnstone's client (optional scopes must be requested — set the server row's Scopes to that scope, or the exchange returns *"Requested audience not available"*).
3. Set the server row's Audience to the downstream client id.

### Revocation & custody

The captured credential is a single per-user secret that can mint for every `oauth_obo` server, so treat it like any long-lived credential:

- **Cut off one user:** unlink their OIDC identity in the admin console (**Users → OIDC identities → delete**). This revokes the captured credential **and** purges their minted cache rows, so future mints fail and cached tokens are dropped; both land with the unlink in one transaction, and if storage fails the unlink answers `503` and changes nothing. A token being minted for the user at that moment is stored only while the credential still exists and its server is still sign-in passthrough, a row stored just before the unlink is purged with it, and a request that already holds the token can finish with it; a sign-in in progress cannot store the credential again. A minted token whose store fails is discarded, and that user's next mint for the server waits 30 seconds. You cannot unlink your own identity. (Warmed in-memory sessions on server nodes self-expire at the access-token TTL; there is no cross-node per-user session-kill.) Removing the user's access at the IdP is the authoritative cut-off.
- The same unlink also purges that user's synthetic `__model_obo__:` gateway-token rows and evicts them from the in-process mint memo of the console and of every node registered within the last hour, whether or not the console currently lists it; no host keeps a delegated model token in memory longer than that hour. A host that cannot confirm the eviction keeps the token in memory until it expires there; the reply's `status` is then `incomplete` and `model_memo_unconfirmed` names those hosts, as the `oidc_identity.delete.memo_eviction` audit event does (the unlink itself is audited as `oidc_identity.delete` as soon as it commits). Deleting the user evicts the same way. Shared `entra_app` model tokens live under the `__app__` pseudo-user and are intentionally not user-deprovisioned; revoking the app credential prevents new mints, while a cached app bearer lasts until `expires_at`.
- **Flush a server's minted tokens** (e.g. after narrowing its audience): the server row's **flush cache** action drops all users' cached tokens for that server. This is **not** a revocation — users re-mint on next use from their still-valid sign-in. It is surfaced honestly (audit `mcp_server.oauth.obo_cache_flushed`, response `effect: cache_flush_remints`) so it is never mistaken for cutting access.
- Per-server revocation in the `oauth_user` sense does not exist for `oauth_obo` — the credential is issuer-scoped and IdP-governed. Revoke at the IdP.

> **Interim for Entra without OBO:** if you don't want host-side minting, admin consent + `preAuthorizedApplications` on each MCP app registration removes the second consent prompt for the plain `oauth_user` flow too (a tenant-config change, no Turnstone code). Tracked in issue #682. It does not remove the per-server connect clicks or per-(user, server) token custody — that is what `oauth_obo` is for.

---

## Lifecycle

1. **First tool call** for a user against an `oauth_user` MCP server: pool dispatch finds no stored token, returns `mcp_consent_required` to the agent. Dashboard renders an inline "Connect" action card.

2. **User clicks Connect**: opens `/v1/api/mcp/oauth/start?server=<name>` in a popup. Browser redirects through the AS authorize endpoint, user grants consent, AS redirects back to `/v1/api/mcp/oauth/callback`. Turnstone exchanges code → tokens via PKCE, validates audience, encrypts, persists in `oauth_tokens`, redirects user back to the originating URL. Before the exchange, the callback checks the response's `iss` against the issuer the user was sent to (RFC 9207): a different `iss`, or a missing one from an authorization server that advertises `authorization_response_iss_parameter_supported`, fails the consent, as does a server whose URL, audience, auth type or authorization server changed since Connect was clicked; the token is stored, replacing any earlier grant, only while the server is still that one, checked in the same transaction as the write. An authorization server that neither sends nor advertises `iss` gets no mix-up protection from this check. The comparison is exact, so an Authorization Server URL naming a multi-tenant alias (such as `.../organizations/v2.0`) cannot complete consent with an authorization server that sends `iss` naming the tenant: set the tenant's own issuer instead. An error from the authorization server is shown once the state, the user and `iss` check out, and a response that repeats any parameter is refused.

3. **Subsequent tool calls** by the same user against the same server reuse the persisted token via the per-(user, server) session pool. Tokens auto-refresh via the refresh-token grant when expired; failed refresh emits `mcp_consent_required` to drive re-consent. A background sweep also refreshes stored tokens between calls, so that unattended runs find a usable one; see [Health checks and keepalive](tools.md#health-checks-and-keepalive) for its timing.

4. **Step-up scope**: when a tool call hits `403` with `WWW-Authenticate: error="insufficient_scope"`, Turnstone emits `mcp_insufficient_scope` with the parsed scope set; the dashboard offers a "Connect with additional scopes" affordance that opens `/v1/api/mcp/oauth/start?server=<name>&scopes=<extra>` so the union of original + new scopes flows into the AS authorize request.

5. **User revoke** (settings modal): `DELETE /v1/api/mcp/oauth/connections/{server_name}` runs the authoritative local delete, then schedules a best-effort RFC 7009 upstream revoke. The response does not wait for the upstream request; each host allows up to 256 concurrent attempts. `oauth_obo` servers and synthetic model-auth rows are excluded: their rows are mint caches, not consents — deleting one only forces a re-mint — so the connections list hides them and the endpoint refuses them with `409`. Revocation for sign-in passthrough happens at the identity layer: unlink the identity or revoke at the IdP.

6. **Admin bulk-revoke** (Phase 9): `POST /v1/api/admin/mcp-servers/{name}/bulk-revoke` drops every user's token for the server. Upstream RFC 7009 revoke is intentionally **not** attempted in bulk (avoids N upstream HTTP calls per admin click); tokens at the AS expire naturally. The per-user revoke endpoint makes a best-effort upstream attempt; confirm invalidation at the AS when required.

**Disabling a server.** Once an admin disables an `oauth_user` or `oauth_obo` server, every tool call, resource read and prompt get for it answers `mcp_server_disabled`, on every host and without waiting for the reload, before any token refresh or mint, the retry after a `401` included. The first refused call takes the server's tools, resources and prompts out of that user's live sessions, and each refused call is logged at INFO (`mcp_pool.server_disabled_refused`). Each call reads the server again once it holds the user's connection to it, so a call that waited behind another, or whose token lookup the disable overtook, is refused too, as is a call to a server deleted meanwhile. While the server is disabled, Connect for it answers `404` and the admin tab does not offer it, sessions neither refresh its grants nor connect it when they start, and the background sweep does not refresh its grants. Disabling deletes no grants, so re-enabling needs no new consent. After a quick disable and re-enable, tools a refused call took out of a live session come back at that user's next session start. While the server is disabled, the dashboard does not list it as waiting for the user's consent, and a consent in progress when it is disabled stores no grant.

During node or console shutdown, pool priming is cancelled and drained before its connections close. Each host gives pending upstream revocations up to five seconds to finish, then cancels remaining attempts and waits up to one second for their cleanup before closing its OAuth HTTP client. A cleanup timeout is logged. Shutdown does not undo a successful local disconnect, and an upstream request that has already arrived may still take effect after cancellation.

---

## Admin status indicators

The MCP Servers admin tab shows per-server status pills (Phase 9):

- **Consented users count** — distinct users with a non-expired token for this server. Surfaced as a `bulk-revoke (N)` button when ≥1; clicking it opens a confirmation dialog. Hidden when 0.
- **Last refresh** — timestamp + outcome (`ok` / `error:ClassName`) of the most recent manual or auto-reconnect refresh. Per node. Absent until at least one refresh has occurred (renders as "never" in the admin UI).

Additional indicators (circuit-breaker state, encryption-key mismatch) are exposed via `get_server_status` on the API but do not yet have a dedicated admin pill — operators see them today via the per-server status text + error tooltip and in audit logs. A future phase may surface these as discrete pills.

---

## Auth-type transitions

| From | To | What happens |
|---|---|---|
| `none` / `static` → `oauth_user` | — | New code path activates for this server. Existing static headers (if any) are no longer sent. Users must authorize on first use. |
| `oauth_user` → `none` / `static` | — | Existing `oauth_tokens` rows are **deleted**: the tokens are bound to the auth model + URL active at consent time, and rows left behind could silently rebind if a row with the old name/URL reappears. Switching back to `oauth_user` later starts clean — users re-consent on next use. This is **not reversible**; the AS-side grants are untouched (revoke upstream via the AS if needed). |
| OAuth `client_id` or `client_secret` rotated | — | Existing tokens may stop refreshing if the AS treats them as bound to the previous client. Bulk-revoke after rotation. |
| `oauth_user` ↔ `oauth_obo` | — | The per-user rows are **deleted** on the flip (they mean different things: per-server AS refresh tokens vs. minted cache). `oauth_audience` and `oauth_scopes` mean different things in each model (a resource indicator vs. an IdP app identifier; AS-consent scopes vs. an rfc8693 exchange scope), so on a flip they **never carry** — each is taken from the request for the target model or set NULL. The admin console clears these fields when you change the auth type, so re-enter the correct values for the new mode; via the API, supply them explicitly (a flip into `oauth_obo` with no `oauth_audience` is rejected, and a non-empty `oauth_scopes` under the `entra` profile is rejected since that leg pins `<audience>/.default`). |
| `oauth_obo` → `none` / `static` | — | Minted cache rows are deleted. |
| `oauth_obo` **audience**, **URL**, or **`oauth_scopes`** changed | — | Minted cache rows are **deleted** (tokens are bound to the audience/URL/scopes at mint time), forcing a fresh mint — so an audience or scope narrowing takes effect immediately, not at token expiry. |

Every transition that changes what a stored row *means* deletes the rows outright — a stale consent or minted token must never be served under new semantics. There is no orphan-and-reactivate path.

---

## Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `MCP OAuth is not configured on this node.` / encryption-key configuration hint | Console or node did not load the shared TOML file | Check the read-only mount, `TURNSTONE_CONFIG`, file ownership, and the same key on every consumer; restart after TOML edits or recreate after changing Compose mounts/environment. |
| OAuth start says the redirect base is not configured | Missing or invalid `[oidc] redirect_base` | Set the public HTTPS origin, with no path/query/fragment, even for local-auth installs; restart the console and nodes. |
| `mcp_consent_required` even after consenting | Token persistence failed, or refresh-token rejected by AS | Check audit log for `mcp_server.oauth.persist_failed` or `mcp_server.oauth.token_revoked`. Re-consent via settings modal. |
| Users have to connect a server again after a while without using it | The authorization server ends idle refresh tokens sooner than Turnstone refreshes them | Lower `user_token_refresh_keepalive_seconds` in `config.toml`; see [Health checks and keepalive](tools.md#health-checks-and-keepalive). |
| `mcp_token_undecryptable_key_unknown` | Encryption key rotated without keeping the previous key in the keyring | Restore the previous key in `mcp_token_encryption_keys` and follow the [key retirement guidance](oauth-storage.md#key-rotation). Reads do not re-encrypt old rows. |
| `mcp_oauth_url_insecure` | MCP server URL is `http://` (not `https://`) on a non-loopback host | Use `https://`. Per-user bearers must not transit cleartext. |
| `mcp_server_disabled` | An admin disabled the server, or deleted it while the call was waiting | Enable it again in the MCP Servers admin tab (a deleted server must be added again). Grants survive a disable, so users do not consent again. |
| `PRM resource identifier does not match the server URL` | The server's protected-resource metadata declares a different resource than the row's canonical Server URL (or, at the origin-level location, its origin) | Compare the Server URL path and spelling with what the server publishes at `/.well-known/oauth-protected-resource<path>`. |
| `AS metadata returned HTTP 404` for an issuer with a path | None of the metadata locations answered | Set the Authorization Server URL override to the issuer exactly as the AS publishes it. A query string or fragment in the issuer is refused with its own message. |
| `resolves to non-public address` on an internal MCP server | Discovery refuses private addresses by default | Enable `mcp.oauth_allow_private_network` (the error names it). If the refused address is the *authorization server* rather than the MCP server, set the Authorization Server URL override too — an issuer named by a fetched document never gets the opt-in. |
| `AS metadata issuer does not match the requested issuer` | Every location that answered published a different `issuer` — usually a catch-all response, or an override whose spelling differs from what the AS declares (a trailing slash is a different identifier) | The error names both values; copy the `issuer` from the AS's own metadata document into the Authorization Server URL verbatim. |
| Tools fail in scheduled / Discord / Slack runs | OAuth-MCP requires browser-based consent | Users must pre-consent via the web UI. Phase 9 dashboard badge surfaces deferred consents from these runs on next login. |
| Circuit breaker open repeatedly | Transport-level errors on the MCP server (DNS, TLS, 5xx) | Check the per-server error pill; auth errors do not trip the breaker. |
| **`oauth_obo`**: every tool call fails, log shows `obo_misconfigured` | Server row has no Audience, or `obo_grant_profile` is unset/unknown | Set the Audience on the server row; set `[oidc] obo_grant_profile` to `entra` or `rfc8693`. |
| **`oauth_obo`**: `obo_mint_rejected` with `AADSTS65001` | Turnstone's app lacks the (admin-consented) delegated grant to this MCP app — often admin consent that didn't propagate | Grant + admin-consent the delegated permission for this resource; verify it shows *Granted*. See the Entra gotcha above. |
| **`oauth_obo`**: "Sign in to Turnstone again" on one server | Captured credential missing/rejected, or a Conditional Access challenge | User re-logs into Turnstone (re-captures the credential). If it persists, check the IdP grant / CA policy. |
| **`oauth_obo`**: tools don't appear at all for a user | User has not signed in since `capture_user_credential` was enabled (no credential captured) | User logs out and back in via OIDC so the refresh credential is captured. |

See also: [headless OAuth operation](operations/mcp-oauth-headless.md) for the cron / channel-driven run caveat.
