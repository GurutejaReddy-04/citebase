"""
Unified Resource Ownership Resolver for CiteBase.

Enforces a single, consistent, fail-closed tenant ownership model across:
- ChromaDB vector collections
- BM25 index sidecars (.json and legacy .pkl)
- Logical collections across API routes (/upload, /query, /collections, /collections/{name}, /reset)

Core Invariants:
1. Every resource evaluates strictly to ResourceOwnership: OWNED, FOREIGN, or UNKNOWN.
2. UNKNOWN is strictly fail-closed: it must never be exposed, queried, or deleted.
3. Pickle deserialization (pickle.load / pickle.loads) is strictly PROHIBITED during ownership inspection.
4. Absence of evidence of another tenant's ownership is NEVER treated as evidence of caller's ownership.
"""

import hashlib
import logging
from enum import Enum
from typing import Any

from auth import TenantContext
from bm25 import inspect_bm25_sidecar
from models import DocumentRecord
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


class ResourceOwnership(str, Enum):
    OWNED = "OWNED"  # Positively proven to belong to the authenticated tenant
    FOREIGN = "FOREIGN"  # Positively proven to belong to a different tenant
    UNKNOWN = "UNKNOWN"  # Cannot be authoritatively proven -> FAIL CLOSED (treat as unowned/deny)


def get_tenant_candidate_physical_names(tenant: TenantContext, logical_name: str) -> list[str]:
    """
    Return candidate physical collection names in priority order for a given tenant:
    1. Modern scoped name (direct or dot-delimited hash-tailed)
    2. Seeded legacy name (only if tenant.is_legacy_tenant)
    3. Pre-migration v6 scoped name (only if len(tenant.tenant_id) > 32)
    4. Unprefixed name (only if seeded default tenant)
    """
    clean_name = logical_name.strip()
    candidates: list[str] = []

    scoped = tenant.get_scoped_collection_name(clean_name)
    if scoped and scoped not in candidates:
        candidates.append(scoped)

    legacy = tenant.get_legacy_scoped_collection_name(clean_name)
    if legacy and legacy not in candidates:
        candidates.append(legacy)

    pre_mig = tenant.get_pre_migration_scoped_collection_name(clean_name)
    if pre_mig and pre_mig not in candidates:
        candidates.append(pre_mig)

    if (
        tenant.tenant_id in ("default_tenant_id", "default_tena")
        and clean_name not in candidates
        and not clean_name.startswith(("t_", "tenant_"))
    ):
        candidates.append(clean_name)

    return candidates


def is_physical_name_claimed_by_other_tenant(
    phys_coll_name: str,
    tenant: TenantContext,
    db: Session,
    candidate_logicals: set[str] | None = None,
) -> bool:
    """
    Check if any OTHER tenant in DocumentRecord could also resolve to phys_coll_name.
    Only called when inspecting unannotated resources lacking authoritative metadata.
    """
    query = db.query(DocumentRecord.tenant_id, DocumentRecord.collection_name).filter(
        DocumentRecord.tenant_id != tenant.tenant_id
    )
    if candidate_logicals:
        query = query.filter(DocumentRecord.collection_name.in_(list(candidate_logicals)))

    other_records = query.all()
    checked_tenants: dict[str, TenantContext] = {}
    for other_tid, other_coll_name in other_records:
        if other_tid not in checked_tenants:
            checked_tenants[other_tid] = TenantContext(
                tenant_id=other_tid,
                tenant_name="other",
                api_key_id="",
                key_prefix="",
                rate_limit_rpm=60,
            )
        other_ctx = checked_tenants[other_tid]
        if phys_coll_name in get_tenant_candidate_physical_names(other_ctx, other_coll_name):
            return True

    return False


def resolve_chroma_collection_ownership(
    phys_coll_name: str,
    tenant: TenantContext,
    db: Session,
    existing_coll: Any | None = None,
    candidate_logicals: set[str] | None = None,
) -> ResourceOwnership:
    """
    Determine whether a physical ChromaDB collection belongs to the calling tenant.

    Fail-closed rules:
    - If collection metadata has explicit tenant_id:
        - If tenant_id == tenant.tenant_id -> OWNED
        - Otherwise -> FOREIGN
    - If collection metadata lacks tenant_id (or collection metadata is empty):
        - Caller MUST have positive DocumentRecords for candidate_logicals (has_own).
        - If foreign DocumentRecords map to this exact physical collection -> FOREIGN
        - If neither metadata nor database records prove caller ownership -> UNKNOWN (fail closed / deny)
    - Prefix matching alone NEVER establishes ownership.
    """
    if existing_coll is not None:
        coll_meta = existing_coll.metadata or {}
        owner_tenant = coll_meta.get("tenant_id")
        if owner_tenant:
            if owner_tenant == tenant.tenant_id:
                return ResourceOwnership.OWNED
            return ResourceOwnership.FOREIGN

    # Metadata absent: check relational database for positive proof
    if not candidate_logicals or len(candidate_logicals) == 0:
        return ResourceOwnership.UNKNOWN

    has_own = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.tenant_id == tenant.tenant_id,
            DocumentRecord.collection_name.in_(list(candidate_logicals)),
        )
        .first()
        is not None
    )
    if not has_own:
        return ResourceOwnership.UNKNOWN

    if is_physical_name_claimed_by_other_tenant(phys_coll_name, tenant, db, candidate_logicals):
        return ResourceOwnership.FOREIGN

    return ResourceOwnership.OWNED


def resolve_bm25_file_ownership(
    phys_coll_name: str,
    tenant: TenantContext,
    db: Session,
    candidate_logicals: set[str] | None = None,
) -> ResourceOwnership:
    """
    Determine whether BM25 index files on disk (.json or .pkl) for phys_coll_name belong to the tenant.

    STRICT SAFETY RULE: NEVER deserializes pickle files.
    - JSON files: Inspect root-level 'tenant_id' or chunk metadatas.
    - Legacy PKL files / unannotated files:
      1. Proven if caller has DocumentRecord rows for candidate_logicals AND no other tenant maps to phys_coll_name.
      2. Proven if modern tenant (128-bit normalized_tid) matches phys_coll_name AND no other tenant maps to it.
      3. Proven if seeded default tenant matches default physical prefix AND no other tenant claims it.
      4. Otherwise -> UNKNOWN (fail closed).
    """
    json_exists, pkl_exists, tid = inspect_bm25_sidecar(phys_coll_name)
    if json_exists and tid:
        if tid == tenant.tenant_id:
            return ResourceOwnership.OWNED
        return ResourceOwnership.FOREIGN

    if not pkl_exists and not json_exists:
        return ResourceOwnership.UNKNOWN

    # For legacy .pkl files or JSON lacking explicit tenant_id:
    # 1. Check if caller has positive database proof
    has_own = False
    if candidate_logicals:
        has_own = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.tenant_id == tenant.tenant_id,
                DocumentRecord.collection_name.in_(list(candidate_logicals)),
            )
            .first()
            is not None
        )

    # 2. Check if another tenant claims this exact physical collection name
    if is_physical_name_claimed_by_other_tenant(phys_coll_name, tenant, db, candidate_logicals):
        return ResourceOwnership.FOREIGN

    if has_own:
        return ResourceOwnership.OWNED

    # 3. For modern tenants with full 128-bit (32 hex char) unique namespace tokens:
    # If the physical file matches the caller's modern scoped prefix and no foreign tenant claims it:
    if (
        not tenant.is_legacy_tenant
        and len(tenant.normalized_tid) >= 32
        and phys_coll_name.startswith(f"t_{tenant.normalized_tid}_")
    ):
        return ResourceOwnership.OWNED

    # 4. For seeded default tenant matching default physical prefix:
    if tenant.tenant_id in ("default_tenant_id", "default_tena") and (
        phys_coll_name.startswith(("t_default_tenant_id_", "t_default_tena_"))
        or (
            candidate_logicals
            and any(
                phys_coll_name in get_tenant_candidate_physical_names(tenant, logical_name)
                for logical_name in candidate_logicals
            )
        )
    ):
        return ResourceOwnership.OWNED

    return ResourceOwnership.UNKNOWN


def resolve_owned_collection(
    logical_name: str,
    tenant: TenantContext,
    db: Session,
    chroma_client: Any,
    existing_colls: dict[str, Any] | None = None,
) -> tuple[str | None, ResourceOwnership]:
    """
    Find physical collection for logical_name that is authoritatively OWNED by tenant.
    Returns (physical_name, ResourceOwnership).
    If a matching collection exists but is FOREIGN, returns (physical_name, FOREIGN).
    If no candidate matches or candidate is UNKNOWN, returns (None, UNKNOWN).
    """
    if existing_colls is None:
        try:
            existing_colls = {c.name: c for c in chroma_client.list_collections()}
        except Exception:  # noqa: BLE001 — fail-closed fallback when ChromaDB listing fails
            existing_colls = {}

    candidates = get_tenant_candidate_physical_names(tenant, logical_name)

    # 1. Check ChromaDB physical candidates
    for cand in candidates:
        if cand in existing_colls:
            ownership = resolve_chroma_collection_ownership(
                phys_coll_name=cand,
                tenant=tenant,
                db=db,
                existing_coll=existing_colls[cand],
                candidate_logicals={logical_name},
            )
            if ownership == ResourceOwnership.OWNED:
                return cand, ResourceOwnership.OWNED
            elif ownership == ResourceOwnership.FOREIGN:
                return cand, ResourceOwnership.FOREIGN

    # 2. Check on-disk BM25 candidates (when Chroma vector collection is absent or deleted)
    for cand in candidates:
        ownership = resolve_bm25_file_ownership(
            phys_coll_name=cand,
            tenant=tenant,
            db=db,
            candidate_logicals={logical_name},
        )
        if ownership == ResourceOwnership.OWNED:
            return cand, ResourceOwnership.OWNED
        elif ownership == ResourceOwnership.FOREIGN:
            return cand, ResourceOwnership.FOREIGN

    # 3. Check relational database records for logical collection name
    has_own = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.tenant_id == tenant.tenant_id,
            DocumentRecord.collection_name == logical_name,
        )
        .first()
        is not None
    )
    if has_own:
        scoped = tenant.get_scoped_collection_name(logical_name)
        if not is_physical_name_claimed_by_other_tenant(scoped, tenant, db, {logical_name}):
            return scoped, ResourceOwnership.OWNED

    return None, ResourceOwnership.UNKNOWN


def resolve_display_collection_name(
    tenant: TenantContext,
    raw_c_name: str | None,
    scoped_to_target: dict[str, str],
) -> str | None:
    """Map an internal physical collection name back to its logical display name for a tenant."""
    if not raw_c_name:
        return raw_c_name
    if raw_c_name in scoped_to_target:
        return scoped_to_target[raw_c_name]
    full_prefix = f"t_{tenant.normalized_tid}_"
    if raw_c_name.startswith(full_prefix):
        return raw_c_name[len(full_prefix) :]
    legacy_prefix = f"t_{tenant.tenant_id[:12]}_"
    if tenant.is_legacy_tenant and raw_c_name.startswith(legacy_prefix):
        return raw_c_name[len(legacy_prefix) :]
    return raw_c_name


def discover_tenant_collections(
    tenant: TenantContext,
    db: Session,
    chroma_client: Any,
    existing_colls: dict[str, Any],
) -> list[str]:
    """Return sorted logical collection names verified as owned by the authenticated tenant."""
    # Relational records store original logical client names (including names 29-45 chars)
    db_docs = (
        db.query(DocumentRecord.collection_name).filter(DocumentRecord.tenant_id == tenant.tenant_id).distinct().all()
    )
    known_logical_names = {r[0] for r in db_docs if r[0]}

    tenant_colls: set[str] = set()

    # 1. Evaluate known logical names via unified ownership resolver
    for l_name in known_logical_names:
        _, ownership = resolve_owned_collection(
            logical_name=l_name,
            tenant=tenant,
            db=db,
            chroma_client=chroma_client,
            existing_colls=existing_colls,
        )
        if ownership == ResourceOwnership.OWNED:
            tenant_colls.add(l_name)

    # 2. Inspect physical collections in ChromaDB with explicit caller metadata
    full_prefix = f"t_{tenant.normalized_tid}_"
    legacy_prefix = f"t_{tenant.tenant_id[:12]}_"
    pre_mig_prefix = None
    if len(tenant.tenant_id) > 32:
        old_tid = (
            tenant.tenant_id
            if len(tenant.tenant_id) <= 36
            else f"{tenant.tenant_id[:24]}{hashlib.sha256(tenant.tenant_id.encode('utf-8')).hexdigest()[:8]}"
        )
        pre_mig_prefix = f"t_{old_tid}_"

    for c_name, coll in existing_colls.items():
        coll_meta = coll.metadata or {}
        is_caller = coll_meta.get("tenant_id") == tenant.tenant_id
        if (
            not is_caller
            and tenant.tenant_id in ("default_tenant_id", "default_tena")
            and coll_meta.get("tenant_id") is None
        ):
            is_caller = not is_physical_name_claimed_by_other_tenant(c_name, tenant, db)

        if is_caller:
            if c_name.startswith(full_prefix):
                tail = c_name[len(full_prefix) :]
                if "." not in tail and tail not in tenant_colls:
                    tenant_colls.add(tail)
            elif tenant.is_legacy_tenant and c_name.startswith(legacy_prefix):
                tail = c_name[len(legacy_prefix) :]
                if tail not in tenant_colls:
                    tenant_colls.add(tail)
            elif pre_mig_prefix and c_name.startswith(pre_mig_prefix):
                tail = c_name[len(pre_mig_prefix) :]
                if "." not in tail and tail not in tenant_colls:
                    tenant_colls.add(tail)
            elif tenant.tenant_id in ("default_tenant_id", "default_tena") and not c_name.startswith("t_"):
                tenant_colls.add(c_name)

    return sorted(tenant_colls)
