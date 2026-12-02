"""
Thin Facade for Policy AST Validation, Surgical Splicing, and Cross-Module Contract Checks.
Re-exports all public APIs from `lox.lang.sandbox`, `lox.lang.splicer`, and `lox.lang.contracts_check`.
"""

from __future__ import annotations

from lox.lang.contracts_check import (
    _collect_scope_locals,
    _extract_module_exports,
    _walk_with_shadowed,
    check_undefined_symbols,
    validate_cross_module_contracts,
)
from lox.lang.sandbox import (
    ALLOWED_DUNDERS,
    ALLOWED_IMPORT_MODULES,
    ALLOWED_LOX_SUBMODULES,
    FORBIDDEN_CALLS,
    FORBIDDEN_DUNDERS,
    FORBIDDEN_IMPORT_NAMES,
    FORBIDDEN_MODULE_ATTRS,
    MODE_ALIASES,
    SAFE_BUILTINS_NAMES,
    SAFE_STDLIB_SUBMODULES,
    PolicyValidationError,
    SandboxASTVisitor,
    expand_leading_tabs,
    format_code_with_line_numbers,
    is_ast_equivalent,
    normalize_mode,
    normalize_skill_key,
    resolve_skill_import,
    skill_key_to_module,
    skill_key_to_relpath,
    smart_dedent,
    validate_python_code,
)
from lox.lang.splicer import (
    audit_policy_ast_hygiene,
    splice_functions_into_policy,
    three_way_ast_merge,
)

__all__ = [
    "ALLOWED_DUNDERS",
    "ALLOWED_IMPORT_MODULES",
    "ALLOWED_LOX_SUBMODULES",
    "FORBIDDEN_CALLS",
    "FORBIDDEN_DUNDERS",
    "FORBIDDEN_IMPORT_NAMES",
    "FORBIDDEN_MODULE_ATTRS",
    "MODE_ALIASES",
    "SAFE_BUILTINS_NAMES",
    "SAFE_STDLIB_SUBMODULES",
    "PolicyValidationError",
    "SandboxASTVisitor",
    "audit_policy_ast_hygiene",
    "check_undefined_symbols",
    "expand_leading_tabs",
    "format_code_with_line_numbers",
    "is_ast_equivalent",
    "normalize_mode",
    "normalize_skill_key",
    "resolve_skill_import",
    "skill_key_to_module",
    "skill_key_to_relpath",
    "smart_dedent",
    "splice_functions_into_policy",
    "three_way_ast_merge",
    "validate_cross_module_contracts",
    "validate_python_code",
    "_collect_scope_locals",
    "_extract_module_exports",
    "_walk_with_shadowed",
]
