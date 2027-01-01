"""CLI admin commands for user and token management.

Entry point: turnstone-admin
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from turnstone.core.storage import StorageBackend


def _get_storage(args: argparse.Namespace) -> Any:
    """Initialize and return the storage backend.

    Precedence (matches turnstone-server): CLI / config.toml ``[database]``
    > ``TURNSTONE_DB_*`` env vars > hardcoded defaults.
    """
    from turnstone.core.storage import init_storage

    def _pick(arg_name: str, env_name: str, default: str = "") -> Any:
        # `is not None` (not truthy) so a legitimate falsy TOML value
        # like `pool_size = 0` or `url = ""` still beats the env fallback.
        val = getattr(args, arg_name, None)
        if val is not None:
            return val
        return os.environ.get(env_name, default)

    db_backend = str(_pick("db_backend", "TURNSTONE_DB_BACKEND", "sqlite"))
    db_url = str(_pick("db_url", "TURNSTONE_DB_URL"))
    db_path = str(_pick("db_path", "TURNSTONE_DB_PATH"))
    db_pool_size = int(_pick("db_pool_size", "TURNSTONE_DB_POOL_SIZE", "2"))
    return init_storage(
        db_backend,
        path=db_path,
        url=db_url,
        pool_size=db_pool_size,
        sslmode=str(_pick("db_sslmode", "TURNSTONE_DB_SSLMODE")),
        sslrootcert=str(_pick("db_sslrootcert", "TURNSTONE_DB_SSLROOTCERT")),
        sslcert=str(_pick("db_sslcert", "TURNSTONE_DB_SSLCERT")),
        sslkey=str(_pick("db_sslkey", "TURNSTONE_DB_SSLKEY")),
    )


def _cmd_create_user(args: argparse.Namespace) -> None:
    import getpass

    from turnstone.core.auth import (
        generate_token,
        hash_password,
        hash_token,
        is_valid_username,
        token_prefix,
    )

    if not is_valid_username(args.username):
        print("Error: invalid username (1-64 chars: letters, digits, . _ -)", file=sys.stderr)
        sys.exit(1)

    storage = _get_storage(args)
    user_id = uuid.uuid4().hex

    # Prompt for password
    password = args.password
    if not password:
        password = getpass.getpass("Password: ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Error: passwords do not match", file=sys.stderr)
            sys.exit(1)

    pw_hash = hash_password(password)
    storage.create_user(user_id, args.username, args.name, pw_hash)
    try:
        storage.assign_role(user_id, "builtin-viewer", "")
        # Provisioning fails closed unless the viewer role holds at least one
        # ACTION authority.  Visibility modifiers (NON_AUTHORITY_PERMISSIONS)
        # do not count: an operator who revoked ``read`` from builtin-viewer
        # would otherwise create a user who could log in but do nothing —
        # the zombie-role side-door the session mint gate also refuses.
        from turnstone.core.auth import NON_AUTHORITY_PERMISSIONS

        if not storage.get_user_permissions(user_id) - NON_AUTHORITY_PERMISSIONS:
            raise RuntimeError("Viewer role has no active permissions")
    except Exception:
        try:
            storage.delete_user(user_id)
        except Exception:
            print(f"Error: failed to roll back incomplete user {user_id}.", file=sys.stderr)
        print(
            "Error: failed to provision viewer access; check database migrations.", file=sys.stderr
        )
        sys.exit(1)
    from turnstone.core.avatars import assign_avatar_color

    assign_avatar_color(storage, user_id, args.name, args.username)
    print(f"Created user: {user_id}")
    print(f"  Username: {args.username}")
    print(f"  Name: {args.name}")
    print("  Role: viewer (read access)")

    if args.token:
        from turnstone.core.auth import reject_unassignable_scopes

        scopes = args.scopes or "read,write,approve"
        scope_err = reject_unassignable_scopes(scopes)
        if scope_err is not None:
            print(f"Error: {scope_err}", file=sys.stderr)
            sys.exit(1)
        raw = generate_token()
        tid = uuid.uuid4().hex
        storage.create_api_token(
            token_id=tid,
            token_hash=hash_token(raw),
            token_prefix=token_prefix(raw),
            user_id=user_id,
            name="initial",
            scopes=scopes,
        )
        print(f"\n  Token: {raw}")
        print(f"  Token ID: {tid}")
        print(f"  Scopes: {scopes}")
        print("  (Save this token now — it cannot be retrieved again)")


def _cmd_create_admin(args: argparse.Namespace) -> None:
    """Create an admin user (or promote an existing one) with full access.

    While ``create-user`` assigns viewer access, this assigns the built-in admin role, mirroring
    the web first-run setup wizard (``POST /api/auth/setup``). Use it for headless installs or to
    promote a reader who needs administrator access.
    """
    import getpass

    from turnstone.core.auth import hash_password, is_valid_username

    if not is_valid_username(args.username):
        print("Error: invalid username (1-64 chars: letters, digits, . _ -)", file=sys.stderr)
        sys.exit(1)

    storage = _get_storage(args)

    # The admin role is seeded by DB migrations; without it we'd leave the
    # account read-only — the exact lockout this command exists to prevent.
    if storage.get_role("builtin-admin") is None:
        print(
            "Error: the built-in admin role is missing — run database migrations first.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Promote an existing viewer or historical account without assigned roles.
    existing = storage.get_user_by_username(args.username)
    if existing is not None:
        user_id = existing["user_id"]
        already_admin = any(
            r.get("role_id") == "builtin-admin" for r in storage.list_user_roles(user_id)
        )
        storage.assign_role(user_id, "builtin-admin", "")
        if already_admin:
            print(f"User '{args.username}' is already an admin (user {user_id}); no change.")
        else:
            print(f"Granted the admin role to existing user '{args.username}' (user {user_id}).")
            print("  Log out and back in for the new access to take effect.")
        return

    # Create a fresh admin user.
    password = args.password
    if not password:
        password = getpass.getpass("Password: ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Error: passwords do not match", file=sys.stderr)
            sys.exit(1)
    # Match the web setup wizard's floor for the most privileged account.
    if len(password) < 8:
        print("Error: password must be at least 8 characters", file=sys.stderr)
        sys.exit(1)

    display_name = args.name or args.username
    user_id = uuid.uuid4().hex
    pw_hash = hash_password(password)
    storage.create_user(user_id, args.username, display_name, pw_hash)
    storage.assign_role(user_id, "builtin-admin", "")
    from turnstone.core.avatars import assign_avatar_color

    assign_avatar_color(storage, user_id, display_name, args.username)
    print(f"Created admin user: {user_id}")
    print(f"  Username: {args.username}")
    print(f"  Name: {display_name}")
    print("  Role: admin (full access)")


def _cmd_create_token(args: argparse.Namespace) -> None:
    from turnstone.core.auth import (
        generate_token,
        hash_token,
        reject_unassignable_scopes,
        token_prefix,
    )

    storage = _get_storage(args)

    if storage.get_user(args.user) is None:
        print(f"Error: user {args.user} not found", file=sys.stderr)
        sys.exit(1)

    scopes = args.scopes or "read,write,approve"
    scope_err = reject_unassignable_scopes(scopes)
    if scope_err is not None:
        print(f"Error: {scope_err}", file=sys.stderr)
        sys.exit(1)

    expires = None
    if args.expires_days:
        from datetime import UTC, datetime, timedelta

        expires = (datetime.now(UTC) + timedelta(days=args.expires_days)).strftime(
            "%Y-%m-%dT%H:%M:%S"
        )

    raw = generate_token()
    tid = uuid.uuid4().hex
    storage.create_api_token(
        token_id=tid,
        token_hash=hash_token(raw),
        token_prefix=token_prefix(raw),
        user_id=args.user,
        name=args.name or "",
        scopes=scopes,
        expires=expires,
    )
    print(f"Token: {raw}")
    print(f"  ID: {tid}")
    print(f"  Scopes: {scopes}")
    if expires:
        print(f"  Expires: {expires}")
    print("  (Save this token now — it cannot be retrieved again)")


def _cmd_list_users(args: argparse.Namespace) -> None:
    storage = _get_storage(args)
    users = storage.list_users()
    if not users:
        print("No users found.")
        return
    for u in users:
        print(f"  {u['user_id'][:12]}..  {u['display_name']}  ({u['created']})")


def _cmd_list_tokens(args: argparse.Namespace) -> None:
    storage = _get_storage(args)
    tokens = storage.list_api_tokens(args.user)
    if not tokens:
        print(f"No tokens found for user {args.user}.")
        return
    for t in tokens:
        exp = f"  expires={t['expires']}" if t.get("expires") else ""
        print(
            f"  {t['token_id'][:12]}..  {t['token_prefix']}..  scopes={t['scopes']}"
            f"  name={t['name']}{exp}"
        )


def _cmd_revoke_token(args: argparse.Namespace) -> None:
    storage = _get_storage(args)
    if storage.delete_api_token(args.token_id):
        print(f"Revoked token {args.token_id}")
    else:
        print("Token not found", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# TLS commands
# ---------------------------------------------------------------------------


def _atomic_write_file(path: str | os.PathLike[str], data: bytes, *, mode: int) -> None:
    """Atomically replace *path* without exposing partial or permissive data."""
    import contextlib
    import stat
    import tempfile
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    absolute_parent = target.parent.absolute()
    if absolute_parent.resolve(strict=True) != absolute_parent:
        raise RuntimeError(f"Refusing output directory with symlink components: {target.parent}")
    parent_stat = target.parent.lstat()
    if (
        stat.S_ISLNK(parent_stat.st_mode)
        or not stat.S_ISDIR(parent_stat.st_mode)
        or parent_stat.st_uid != os.geteuid()
    ):
        raise RuntimeError(f"Refusing unsafe output directory: {target.parent}")
    if target.is_symlink():
        raise RuntimeError(f"Refusing to replace symlink: {target}")

    fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        directory_fd = os.open(target.parent, directory_flags)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()


def _cmd_tls_bootstrap(args: argparse.Namespace) -> None:
    """Initialize CA and issue certs offline."""
    import contextlib
    import os
    from pathlib import Path

    from lacme import CertificateAuthority, FileStore

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(PermissionError):
        os.chmod(out_dir, 0o700)  # Restrict access — contains CA private key

    store = FileStore(str(out_dir))
    ca = CertificateAuthority(store, name="turnstone")
    ca.init(cn="Turnstone CA", validity_days=3650)
    print(f"CA initialized in {out_dir} (permissions: 0700)")

    # Write CA cert to a well-known location
    ca_cert_path = out_dir / "ca.pem"
    ca_cert_path.write_bytes(ca.root_cert_pem)
    with contextlib.suppress(PermissionError):
        os.chmod(ca_cert_path, 0o644)
    print(f"CA cert: {ca_cert_path}")

    from turnstone.core.tls import parse_certificate_identifier

    # Issue certs for requested DNS names or IP literals. CertificateAuthority
    # saves through FileStore and returns its authoritative encoded paths; IPv6
    # and other non-portable keys must never be projected into a guessed path.
    for raw_identifier in args.issue:
        identifier = parse_certificate_identifier(raw_identifier)
        bundle = ca.issue([identifier], validity_hours=48)
        if bundle.cert_path is None:
            raise RuntimeError("FileStore did not return the issued certificate path")
        print(f"Issued: {bundle.domain} -> {bundle.cert_path.parent}")

    print(f"\nBootstrap complete. {len(args.issue)} cert(s) issued.")
    print(f"CA and certs written to: {out_dir}")


def _cmd_tls_issue(args: argparse.Namespace) -> None:
    """Request a cert from the console's ACME endpoint."""
    import os
    from pathlib import Path

    from lacme import SyncClient

    from turnstone.core.auth import (
        JWT_AUD_CONSOLE,
        TLS_ACME_TOKEN_SOURCE,
        ServiceTokenManager,
        load_jwt_secret,
    )
    from turnstone.core.tls import (
        TurnstoneAutoApproveChallengeHandler,
        build_acme_http_client,
        normalize_certificate_identifiers,
    )

    console_url = args.console_url
    if not console_url:
        console_url = _discover_console_url(args)

    identifiers = normalize_certificate_identifiers([args.domain, *args.san])
    identifier_strings = [str(value) for value in identifiers]
    directory_url = f"{console_url}/acme/directory"
    print(f"Requesting cert for {identifier_strings} from {directory_url}")

    enrollment_tokens = ServiceTokenManager(
        user_id="admin-cli",
        scopes=frozenset({"service"}),
        source=TLS_ACME_TOKEN_SOURCE,
        secret=load_jwt_secret(),
        audience=JWT_AUD_CONSOLE,
    )
    http_client = build_acme_http_client(
        console_url,
        external_url=os.environ.get("TURNSTONE_ACME_EXTERNAL_URL", ""),
        token_provider=lambda: enrollment_tokens.token,
    )

    with SyncClient(
        directory_url=directory_url,
        http_client=http_client,
        challenge_handler=TurnstoneAutoApproveChallengeHandler(),
        allow_insecure=True,
    ) as client:
        bundle = client.issue(identifiers)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_file(out_dir / "cert.pem", bundle.cert_pem, mode=0o644)
    _atomic_write_file(out_dir / "fullchain.pem", bundle.fullchain_pem, mode=0o644)
    _atomic_write_file(out_dir / "key.pem", bundle.key_pem, mode=0o600)

    print(f"Certificate written to {out_dir}/")
    print("  cert.pem      (leaf certificate)")
    print("  fullchain.pem (cert + chain)")
    print("  key.pem       (private key, 0600)")


def _cmd_tls_ca_cert(args: argparse.Namespace) -> None:
    """Download the CA root certificate from the console."""
    import httpx2

    console_url = args.console_url
    if not console_url:
        console_url = _discover_console_url(args)

    # Preserve an explicitly trusted HTTPS bootstrap endpoint. Plain HTTP is
    # still supported for direct trusted-network deployments and remains TOFU.
    base = console_url.rstrip("/")
    url = f"{base}/acme/ca.pem"
    print(f"Fetching CA cert from {url}")
    if url.startswith("http://"):
        print("WARNING: Fetching over plain HTTP — verify the fingerprint below")

    resp = httpx2.get(url, follow_redirects=False, trust_env=False)
    resp.raise_for_status()

    # Show fingerprint for out-of-band verification
    import hashlib

    fingerprint = hashlib.sha256(resp.content).hexdigest()
    print(f"CA cert SHA-256: {fingerprint}")

    from pathlib import Path

    _atomic_write_file(Path(args.out), resp.content, mode=0o644)
    print(f"CA cert written to {args.out}")


def _cmd_tls_list(args: argparse.Namespace) -> None:
    """List certificates from the console."""
    import httpx2

    console_url = args.console_url
    if not console_url:
        console_url = _discover_console_url(args)

    url = f"{console_url}/v1/api/admin/tls/certs"
    headers = {}
    # Prefer JWT via ServiceTokenManager when JWT secret is available
    from turnstone.core.auth import jwt_secret_if_configured

    jwt_secret = jwt_secret_if_configured() or ""
    if jwt_secret:
        from turnstone.core.auth import JWT_AUD_CONSOLE, ServiceTokenManager

        mgr = ServiceTokenManager(
            user_id="admin-cli",
            scopes=frozenset({"read", "write", "approve", "service"}),
            source="cli",
            secret=jwt_secret,
            audience=JWT_AUD_CONSOLE,
        )
        headers["Authorization"] = f"Bearer {mgr.token}"
    resp = httpx2.get(url, headers=headers)
    resp.raise_for_status()
    data = resp.json()

    certs = data.get("certs", [])
    if not certs:
        print("No certificates issued.")
        return

    print(f"{'DOMAIN':<30s} {'ISSUED':<22s} {'EXPIRES':<22s}")
    print("-" * 74)
    for c in certs:
        print(f"{c['domain']:<30s} {c['issued_at']:<22s} {c['expires_at']:<22s}")


def _cmd_list_node_metadata(args: argparse.Namespace) -> None:
    """List metadata for a node."""
    import json

    storage = _get_storage(args)
    rows = storage.get_node_metadata(args.node_id)
    if not rows:
        print(f"No metadata for node: {args.node_id}")
        return

    print(f"{'KEY':<20s} {'VALUE':<40s} {'SOURCE':<8s} {'UPDATED':<20s}")
    print("-" * 88)
    for r in rows:
        val = r["value"]
        try:
            parsed = json.loads(val)
            val_str = json.dumps(parsed) if isinstance(parsed, (dict, list)) else str(parsed)
        except (ValueError, TypeError, RecursionError):
            val_str = val
        if len(val_str) > 38:
            val_str = val_str[:35] + "..."
        key_str = r["key"]
        if len(key_str) > 18:
            key_str = key_str[:15] + "..."
        print(f"{key_str:<20s} {val_str:<40s} {r['source']:<8s} {r['updated']:<20s}")


def _cmd_set_node_metadata(args: argparse.Namespace) -> None:
    """Set a metadata key on a node."""
    import json

    storage = _get_storage(args)

    # Check for auto-source conflict
    existing = storage.get_node_metadata(args.node_id)
    for r in existing:
        if r["key"] == args.key and r["source"] == "auto":
            print(f"Error: cannot overwrite auto-populated key: {args.key}", file=sys.stderr)
            sys.exit(1)

    # Try JSON parse, fall back to string
    try:
        value = json.loads(args.value)
    except (ValueError, TypeError, RecursionError):
        value = args.value

    storage.set_node_metadata(args.node_id, args.key, json.dumps(value), source="user")
    print(f"Set {args.key}={json.dumps(value)} on {args.node_id}")


def _cmd_delete_node_metadata(args: argparse.Namespace) -> None:
    """Delete a metadata key from a node."""
    storage = _get_storage(args)

    existing = storage.get_node_metadata(args.node_id)
    for r in existing:
        if r["key"] == args.key and r["source"] == "auto":
            print(f"Error: cannot delete auto-populated key: {args.key}", file=sys.stderr)
            sys.exit(1)

    deleted = storage.delete_node_metadata(args.node_id, args.key)
    if deleted:
        print(f"Deleted {args.key} from {args.node_id}")
    else:
        print(f"Key not found: {args.key} on {args.node_id}", file=sys.stderr)
        sys.exit(1)


def _cmd_export(args: argparse.Namespace) -> None:
    """Export a workstream as an OpenAI messages envelope (JSON, or zip with --children)."""
    from turnstone.core.export import WorkstreamNotFoundError, export_workstream

    storage = _get_storage(args)
    try:
        result = export_workstream(storage, args.ws_id, children=args.children)
    except WorkstreamNotFoundError:
        print(f"Workstream not found: {args.ws_id}", file=sys.stderr)
        sys.exit(1)

    if args.output == "-":
        if result.content_type == "application/zip" and sys.stdout.isatty():
            print(
                "Refusing to write zip bytes to a terminal; use --output FILE or pipe.",
                file=sys.stderr,
            )
            sys.exit(1)
        if result.content_type == "application/zip":
            sys.stdout.buffer.write(result.data)
        else:
            sys.stdout.write(result.data.decode("utf-8"))
    else:
        with open(args.output, "wb") as fh:
            fh.write(result.data)
        print(f"Wrote {len(result.data)} bytes to {args.output}", file=sys.stderr)


def _discover_console_url(args: argparse.Namespace) -> str:
    """Find the console URL in the services table of the configured database."""
    try:
        storage: StorageBackend = _get_storage(args)
    except Exception as exc:
        print(f"Could not open storage to find the console: {exc}", file=sys.stderr)
        print("Pass --console-url to name the console instead.", file=sys.stderr)
        sys.exit(1)
    consoles = storage.list_services("console", max_age_seconds=3600)
    if not consoles:
        print(
            "No console found in services table. Use --console-url explicitly.",
            file=sys.stderr,
        )
        sys.exit(1)
    return consoles[0]["url"]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _cmd_orphan_conversations(args: argparse.Namespace) -> None:
    """Scan for (and with --delete purge) conversation rows whose workstream is gone."""
    storage = _get_storage(args)
    orphans = storage.list_orphan_conversations()
    if not orphans:
        print("No orphan conversation rows.")
        return
    width = max(len(o["ws_id"]) for o in orphans)
    print(f"{'ws_id':<{width}}  {'rows':>5}  {'refs':>4}  first       last")
    for o in orphans:
        print(
            f"{o['ws_id']:<{width}}  {o['rows']:>5}  {o['attachment_refs']:>4}  "
            f"{(o['first'] or '')[:10]}  {(o['last'] or '')[:10]}"
        )
    total_rows = sum(o["rows"] for o in orphans)
    total_refs = sum(o["attachment_refs"] for o in orphans)
    print(
        f"\n{len(orphans)} orphan workstream(s), {total_rows} conversation row(s), "
        f"{total_refs} attachment ref(s)."
    )
    if not args.delete:
        print("Re-run with --delete to purge them.")
        return
    if not args.yes:
        reply = input(f"Delete {total_rows} row(s) across {len(orphans)} workstream(s)? [y/N] ")
        if reply.strip().lower() not in ("y", "yes"):
            print("Aborted.", file=sys.stderr)
            sys.exit(1)
    result = storage.delete_orphan_conversations([o["ws_id"] for o in orphans])
    summary = (
        f"Purged {result['rows']} row(s) across {result['workstreams']} workstream(s); "
        f"released {result['released_refs']} attachment ref(s)"
    )
    if result["skipped"]:
        summary += f"; skipped {result['skipped']} re-registered workstream(s)"
    print(summary + ".")


def _cmd_rerank_calibrate(args: argparse.Namespace) -> None:
    from turnstone.core.bootstrap_secrets import register_bootstrap_values
    from turnstone.core.config import get_rerank_instruction
    from turnstone.core.config_store import ConfigStore
    from turnstone.core.rerank_calibrate import calibrate_model, merge_calibration_into_caps

    register_bootstrap_values()  # a stored key may not resolve to a bootstrap secret

    storage = _get_storage(args)
    try:
        config_store = ConfigStore(storage)
    except Exception as e:
        print(f"Could not load the stored settings: {e}", file=sys.stderr)
        sys.exit(1)

    alias = str(args.model).strip()
    row = storage.get_model_definition_by_alias(alias)
    if row is None:
        print(f"No model definition with alias {alias!r}. Add it in the admin Models tab.")
        sys.exit(1)
    base_url = str(row.get("base_url") or "").strip()
    if not base_url:
        print(
            f"Model {alias!r} has no base_url — a reranker's base_url must be a Cohere/Jina-"
            "compatible /rerank endpoint.",
            file=sys.stderr,
        )
        sys.exit(1)

    # The query instruction is global (applies to whichever endpoint resolves):
    # explicit stored value wins, else config.toml/env.
    instruction = str(config_store.get("tools.rerank_instruction") or "").strip() or (
        get_rerank_instruction()
    )
    # Calibration is a manual, one-shot op against a possibly-cold endpoint, so a
    # generous timeout (vs the per-turn 15s cap) keeps a first-request compile
    # from failing it; calibrate() also warms the endpoint up first.
    # The key the console's Re-calibrate sends: a secret:// reference resolves through the store,
    # and the value follows the rule every model key does. Neither refusal quotes the key.
    from turnstone.core.http_headers import HeaderValueError
    from turnstone.core.model_registry import probe_api_key
    from turnstone.core.secret_refs import SecretError

    try:
        api_key = probe_api_key(str(row.get("api_key") or ""))
    except SecretError as e:
        print(f"Model {alias!r}: api_key could not be resolved: {e}", file=sys.stderr)
        sys.exit(1)
    except HeaderValueError as e:
        print(f"Model {alias!r}: {e}", file=sys.stderr)
        sys.exit(1)
    try:
        result = calibrate_model(
            base_url,
            str(row.get("model") or ""),
            api_key,
            instruction=instruction,
            timeout=60.0,
        )
    except Exception as e:  # network / endpoint failure surfaces to the operator
        print(f"Calibration failed: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Reranker:        {alias} ({result.model})")
    print(f"Raw score scale: {result.raw_scale}")
    print(
        f"Relevant   (n={result.n_relevant}): "
        f"{result.relevant_min:.4f} .. {result.relevant_max:.4f}"
    )
    print(
        f"Irrelevant (n={result.n_irrelevant}): "
        f"{result.irrelevant_min:.4f} .. {result.irrelevant_max:.4f}"
    )
    if not result.separated:
        # A no-separation result is still a valid recorded outcome (the
        # rerank_scale marker is set, threshold 0) — align with the calibrate
        # endpoint, which persists the marker on separated=False ("calibrated, no
        # floor"). Persist on --apply, otherwise just recommend; exit 0 either way.
        print(
            "\nNo clean separation between relevant and irrelevant probes: this endpoint can't "
            "be thresholded reliably (is it a real reranker, and is the model name right?). "
            "Not recommending a floor."
        )
        if args.apply:
            storage.update_model_definition(
                row["definition_id"],
                capabilities=merge_calibration_into_caps(row.get("capabilities"), result),
            )
            print(f"Recorded calibration on model {alias!r}: no floor (no clean separation).")
        else:
            print(f"Re-run with --apply to record the calibration on model {alias!r}.")
        return

    print(f"\nSuggested per-model rerank floor = {result.suggested_threshold}")
    if args.apply:
        storage.update_model_definition(
            row["definition_id"],
            capabilities=merge_calibration_into_caps(row.get("capabilities"), result),
        )
        print(f"Applied to model {alias!r}: rerank_threshold = {result.suggested_threshold}")
    else:
        print(f"Re-run with --apply to write it onto model {alias!r}.")


def main() -> None:
    """Entry point for turnstone-admin CLI."""
    parser = argparse.ArgumentParser(
        prog="turnstone-admin",
        description="Turnstone user and token administration",
    )
    from turnstone.core.config import add_config_arg, apply_config

    add_config_arg(parser)
    apply_config(parser, ["database"])
    sub = parser.add_subparsers(dest="command")

    p_cu = sub.add_parser("create-user", help="Create a new user")
    p_cu.add_argument("--username", required=True, help="Login username")
    p_cu.add_argument("--name", required=True, help="Display name")
    p_cu.add_argument("--password", default="", help="Password (prompted if not provided)")
    p_cu.add_argument("--token", action="store_true", help="Also create an initial API token")
    p_cu.add_argument("--scopes", default="read,write,approve", help="Scopes for initial token")

    p_ca = sub.add_parser(
        "create-admin",
        help="Create an admin user (or promote an existing one) with full access",
    )
    p_ca.add_argument("--username", required=True, help="Login username")
    p_ca.add_argument("--name", default="", help="Display name (defaults to the username)")
    p_ca.add_argument(
        "--password",
        default="",
        help="Password (prompted if omitted; ignored when promoting an existing user)",
    )

    p_ct = sub.add_parser("create-token", help="Create an API token for a user")
    p_ct.add_argument("--user", required=True, help="User ID")
    p_ct.add_argument("--name", default="", help="Human label for the token")
    p_ct.add_argument("--scopes", default="read,write", help="Comma-separated scopes")
    p_ct.add_argument("--expires-days", type=int, default=None, help="Days until expiry")

    sub.add_parser("list-users", help="List all users")

    p_lt = sub.add_parser("list-tokens", help="List tokens for a user")
    p_lt.add_argument("--user", required=True, help="User ID")

    p_rt = sub.add_parser("revoke-token", help="Revoke an API token")
    p_rt.add_argument("--token-id", required=True, help="Token ID to revoke")

    # TLS subcommands
    p_bootstrap = sub.add_parser(
        "tls-bootstrap",
        help="Initialize CA and issue certs offline (no running console needed)",
    )
    p_bootstrap.add_argument("--out", required=True, help="Output directory for PEM files")
    p_bootstrap.add_argument(
        "--issue",
        action="append",
        default=[],
        help="DNS name or IP address to issue a cert for (repeatable)",
    )

    p_issue = sub.add_parser("tls-issue", help="Request cert from console ACME")
    p_issue.add_argument("domain", help="Primary DNS name or IP address for the certificate")
    p_issue.add_argument(
        "--san",
        action="append",
        default=[],
        help="Additional DNS or IP SAN (repeatable)",
    )
    p_issue.add_argument("--out", default=".", help="Output directory for PEM files")
    p_issue.add_argument(
        "--console-url", default="", help="Console URL (discovered from DB if empty)"
    )

    p_cacert = sub.add_parser("tls-ca-cert", help="Download CA root certificate")
    p_cacert.add_argument("--out", default="ca.pem", help="Output file path")
    p_cacert.add_argument("--console-url", default="", help="Console URL")

    p_tlslist = sub.add_parser("tls-list", help="List managed certificates")
    p_tlslist.add_argument("--console-url", default="", help="Console URL")

    # Node metadata commands
    p_lnm = sub.add_parser("list-node-metadata", help="List metadata for a node")
    p_lnm.add_argument("node_id", help="Node ID")

    p_snm = sub.add_parser("set-node-metadata", help="Set a metadata key on a node")
    p_snm.add_argument("node_id", help="Node ID")
    p_snm.add_argument("key", help="Metadata key")
    p_snm.add_argument("value", help="Value (JSON or plain string)")

    p_dnm = sub.add_parser("delete-node-metadata", help="Delete a metadata key from a node")
    p_dnm.add_argument("node_id", help="Node ID")
    p_dnm.add_argument("key", help="Metadata key")

    # Export
    p_export = sub.add_parser("export", help="Export a workstream as OpenAI messages JSON")
    p_export.add_argument("ws_id", help="Workstream id to export")
    p_export.add_argument(
        "--children",
        action="store_true",
        help="Bundle the workstream and everything it started as a zip, one JSON each",
    )
    p_export.add_argument("--output", "-o", default="-", help="Output file path, or - for stdout")

    p_cal = sub.add_parser(
        "rerank-calibrate",
        help="Probe a reranker model definition and recommend its per-model floor",
    )
    p_cal.add_argument(
        "--model", required=True, help="Alias of the reranker model definition to calibrate"
    )
    p_cal.add_argument(
        "--apply",
        action="store_true",
        help="Write the calibration onto the model's capabilities",
    )

    p_orph = sub.add_parser(
        "orphan-conversations",
        help="Scan (and with --delete purge) conversation rows whose workstream row is gone",
    )
    p_orph.add_argument(
        "--delete", action="store_true", help="Purge the orphans after the scan report"
    )
    p_orph.add_argument("--yes", action="store_true", help="Skip the interactive confirmation")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    dispatch = {
        "create-user": _cmd_create_user,
        "create-admin": _cmd_create_admin,
        "create-token": _cmd_create_token,
        "list-users": _cmd_list_users,
        "list-tokens": _cmd_list_tokens,
        "revoke-token": _cmd_revoke_token,
        "tls-bootstrap": _cmd_tls_bootstrap,
        "tls-issue": _cmd_tls_issue,
        "tls-ca-cert": _cmd_tls_ca_cert,
        "tls-list": _cmd_tls_list,
        "list-node-metadata": _cmd_list_node_metadata,
        "set-node-metadata": _cmd_set_node_metadata,
        "delete-node-metadata": _cmd_delete_node_metadata,
        "export": _cmd_export,
        "orphan-conversations": _cmd_orphan_conversations,
        "rerank-calibrate": _cmd_rerank_calibrate,
    }
    dispatch[args.command](args)
