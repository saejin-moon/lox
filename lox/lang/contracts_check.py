"""
Undefined-Symbol Gate, Cross-Module Contract Validator, and Pyright `.pyi` Stub Runner.
"""

from __future__ import annotations

import ast
import symtable

from lox.lang.sandbox import (
    SAFE_BUILTINS_NAMES,
    PolicyValidationError,
    expand_leading_tabs,
    normalize_skill_key,
    resolve_skill_import,
    skill_key_to_module,
    skill_key_to_relpath,
    smart_dedent,
)


def _add_assign_target_names(tgt: ast.AST, out: set[str]) -> None:
    if isinstance(tgt, ast.Name):
        out.add(tgt.id)
    elif isinstance(tgt, (ast.Tuple, ast.List)):
        for elt in tgt.elts:
            _add_assign_target_names(elt, out)
    elif isinstance(tgt, ast.Starred):
        _add_assign_target_names(tgt.value, out)


def _extract_module_exports(tree: ast.Module) -> tuple[set[str], bool]:
    """Returns `(exported_names, has_star_import)` for a skill module AST."""
    exports: set[str] = set()
    has_star = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            exports.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                _add_assign_target_names(t, exports)
        elif isinstance(node, ast.AnnAssign):
            _add_assign_target_names(node.target, exports)
        elif isinstance(node, ast.Import):
            for al in node.names:
                exports.add(al.asname or al.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                if al.name == "*":
                    has_star = True
                else:
                    exports.add(al.asname or al.name)
    return exports, has_star


def _collect_scope_locals(node: ast.AST) -> set[str]:
    """Collects parameter/local assignment/import/match names inside a function or comprehension scope."""
    locals_set: set[str] = set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        args = node.args
        for a in (
            list(getattr(args, "posonlyargs", []))
            + list(args.args)
            + list(args.kwonlyargs)
        ):
            locals_set.add(a.arg)
        if args.vararg is not None:
            locals_set.add(args.vararg.arg)
        if args.kwarg is not None:
            locals_set.add(args.kwarg.arg)
    if isinstance(node, ast.Lambda):
        return locals_set

    stack: list[ast.AST] = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            locals_set.add(cur.name)
            continue
        if isinstance(cur, ast.Assign):
            for t in cur.targets:
                _add_assign_target_names(t, locals_set)
        elif isinstance(cur, ast.AnnAssign):
            _add_assign_target_names(cur.target, locals_set)
        elif isinstance(cur, (ast.For, ast.AsyncFor)):
            _add_assign_target_names(cur.target, locals_set)
        elif isinstance(cur, (ast.With, ast.AsyncWith)):
            for it in cur.items:
                if it.optional_vars is not None:
                    _add_assign_target_names(it.optional_vars, locals_set)
        elif isinstance(cur, ast.ExceptHandler) and cur.name:
            locals_set.add(cur.name)
        elif isinstance(cur, ast.NamedExpr):
            _add_assign_target_names(cur.target, locals_set)
        elif isinstance(cur, ast.comprehension):
            _add_assign_target_names(cur.target, locals_set)
        elif isinstance(cur, (ast.Import, ast.ImportFrom)):
            for al in cur.names:
                if al.name != "*":
                    locals_set.add(al.asname or al.name.split(".")[0])
        elif isinstance(cur, ast.MatchAs) and cur.name:
            locals_set.add(cur.name)
        elif isinstance(cur, ast.MatchStar) and cur.name:
            locals_set.add(cur.name)
        elif isinstance(cur, ast.MatchMapping) and cur.rest:
            locals_set.add(cur.rest)
        for ch in ast.iter_child_nodes(cur):
            stack.append(ch)
    return locals_set


def _walk_with_shadowed(tree: ast.AST):
    """Yields `(ast_node, shadowed_names)` respecting local bindings in inner scopes."""

    def _visit(node: ast.AST, shadowed: frozenset[str]):
        yield node, shadowed
        next_shadowed = shadowed
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            next_shadowed = shadowed | frozenset(_collect_scope_locals(node))
        elif isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            gen_names: set[str] = set()
            for comp in node.generators:
                _add_assign_target_names(comp.target, gen_names)
            next_shadowed = shadowed | frozenset(gen_names)
        for ch in ast.iter_child_nodes(node):
            yield from _visit(ch, next_shadowed)

    return _visit(tree, frozenset())


def check_undefined_symbols(
    policy_code: str,
    skills: dict[str, str] | None = None,
    allowed_globals: frozenset[str] = frozenset(),
) -> None:
    """
    Fast (<2ms) CPython `symtable` undefined-symbol and cross-skill export gate.
    Uses `SAFE_BUILTINS_NAMES` (matching runtime `SAFE_BUILTINS` 1-to-1) so builtins
    absent from the sandbox (e.g. `print`, `dir`, `id`) are caught at compile time.
    """
    known_builtins = SAFE_BUILTINS_NAMES | frozenset(
        {"__name__", "__doc__", "__builtins__", "__package__", "__class__", "skills"}
    )
    global_env = known_builtins | frozenset(allowed_globals)

    skill_map: dict[str, str] = {}
    for raw_k, raw_v in (skills or {}).items():
        nk = normalize_skill_key(raw_k)
        if nk:
            skill_map[nk] = raw_v
    known_skill_keys = set(skill_map.keys())
    skill_pkg_names = {k.split("/", 1)[0] for k in known_skill_keys if "/" in k}
    skill_exports: dict[str, set[str]] = {}
    skill_has_star: dict[str, bool] = {}

    sources: list[tuple[str, str]] = []
    parsed_skill_trees: dict[str, ast.Module] = {}
    for s_name, s_src in sorted(skill_map.items()):
        if not s_src or not s_src.strip():
            continue
        cleaned = smart_dedent(expand_leading_tabs(s_src)).strip()
        rel_fn = skill_key_to_relpath(s_name)
        try:
            tree = ast.parse(cleaned, filename=rel_fn)
        except SyntaxError as exc:
            raise PolicyValidationError(
                f"SyntaxError in {rel_fn} line {exc.lineno}: {exc.msg}"
            ) from exc
        exp, has_star = _extract_module_exports(tree)
        skill_exports[s_name] = exp
        skill_has_star[s_name] = has_star
        parsed_skill_trees[s_name] = tree
        sources.append((rel_fn, cleaned))

    # Propagate transitive `from skills.<mod> import *` exports across skill modules
    for _ in range(len(parsed_skill_trees) + 1):
        changed_exp = False
        for s_name, s_tree in parsed_skill_trees.items():
            for st in s_tree.body:
                if isinstance(st, ast.ImportFrom) and str(st.module or "").startswith(
                    "skills."
                ):
                    dep = resolve_skill_import(str(st.module), known_skill_keys)
                    if dep in skill_exports and any(al.name == "*" for al in st.names):
                        before_n = len(skill_exports[s_name])
                        skill_exports[s_name] |= skill_exports[dep]
                        if (
                            not skill_has_star.get(dep, False)
                            and len(skill_exports[s_name]) > before_n
                        ):
                            changed_exp = True
        if not changed_exp:
            break

    cleaned_pol = smart_dedent(expand_leading_tabs(policy_code or "")).strip()
    if cleaned_pol:
        sources.append(("policy.py", cleaned_pol))

    for filename, src in sources:
        try:
            tree = ast.parse(src, filename=filename)
        except SyntaxError as exc:
            raise PolicyValidationError(
                f"SyntaxError in {filename} line {exc.lineno}: {exc.msg}"
            ) from exc

        from lox.lang.bundle import extract_skill_imports

        imp_info = extract_skill_imports(
            tree, known_skill_keys, pkg_names=skill_pkg_names
        )
        missing_mods = list(imp_info.missing_refs)
        if skills is not None:
            for rk in sorted(imp_info.referenced_keys - known_skill_keys):
                missing_mods.append(skill_key_to_module(rk))
            # Also catch `from skills import foo` when skills == {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "skills":
                    for al in node.names:
                        if al.name == "*":
                            continue
                        cand = normalize_skill_key(al.name)
                        if cand not in known_skill_keys and cand not in skill_pkg_names:
                            missing_mods.append(f"skills.{al.name}")
        if missing_mods and (skill_map or skills is not None):
            raise PolicyValidationError(
                f"Undefined skill module '{missing_mods[0]}' imported in {filename}"
            )
        for s_mod, sym_name in imp_info.direct_symbols.values():
            if s_mod in skill_exports and not skill_has_star.get(s_mod, False):
                if sym_name not in skill_exports[s_mod]:
                    raise PolicyValidationError(
                        f"Symbol '{sym_name}' not exported by {skill_key_to_relpath(s_mod)} (referenced in {filename})"
                    )
        skill_aliases: dict[str, str] = dict(imp_info.module_aliases)

        for node, shadowed in _walk_with_shadowed(tree):
            if isinstance(node, ast.Attribute) and not node.attr.startswith("_"):
                if (
                    isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Attribute)
                    and isinstance(node.value.value.value, ast.Name)
                    and node.value.value.value.id == "skills"
                    and "skills" not in shadowed
                ):
                    s_mod = f"{node.value.value.attr}/{node.value.attr}"
                    if s_mod in skill_exports and not skill_has_star.get(s_mod, False):
                        if node.attr not in skill_exports[s_mod]:
                            raise PolicyValidationError(
                                f"Symbol 'skills.{node.value.value.attr}.{node.value.attr}.{node.attr}' "
                                f"not found in {skill_key_to_relpath(s_mod)} (referenced in {filename})"
                            )
                elif (
                    isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "skills"
                    and "skills" not in shadowed
                ):
                    s_mod = node.value.attr
                    if s_mod in skill_exports and not skill_has_star.get(s_mod, False):
                        if node.attr not in skill_exports[s_mod]:
                            raise PolicyValidationError(
                                f"Symbol 'skills.{s_mod}.{node.attr}' not found in {skill_key_to_relpath(s_mod)} (referenced in {filename})"
                            )
                elif (
                    isinstance(node.value, ast.Name)
                    and node.value.id in skill_aliases
                    and node.value.id not in shadowed
                ):
                    s_mod = skill_aliases[node.value.id]
                    if s_mod in skill_exports and not skill_has_star.get(s_mod, False):
                        if node.attr not in skill_exports[s_mod]:
                            raise PolicyValidationError(
                                f"Symbol '{node.value.id}.{node.attr}' not found in {skill_key_to_relpath(s_mod)} (referenced in {filename})"
                            )

        try:
            top_st = symtable.symtable(src, filename, "exec")
        except SyntaxError as exc:
            raise PolicyValidationError(
                f"SyntaxError in {filename} line {exc.lineno}: {exc.msg}"
            ) from exc

        mod_defined: set[str] = set()
        for sym in top_st.get_symbols():
            if sym.is_local() or sym.is_imported():
                mod_defined.add(sym.get_name())
        # Also include explicit star-imported symbols from known skills or 2-level skill packages
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and any(
                al.name == "*" for al in node.names
            ):
                mod = str(node.module or "")
                if mod == "skills":
                    for k in known_skill_keys:
                        mod_defined.add(k.split("/", 1)[0])
                elif mod.startswith("skills."):
                    tail = mod[len("skills.") :]
                    if tail in skill_pkg_names and tail not in known_skill_keys:
                        for k in known_skill_keys:
                            if k.startswith(f"{tail}/"):
                                mod_defined.add(k.split("/", 1)[1])
                    else:
                        s_mod = resolve_skill_import(mod, known_skill_keys)
                        if s_mod in skill_exports:
                            mod_defined.update(skill_exports[s_mod])

        valid_globals = global_env | mod_defined

        def _check_table(tbl: symtable.SymbolTable, is_root: bool) -> None:
            for sym in tbl.get_symbols():
                nm = sym.get_name()
                if is_root:
                    if (
                        sym.is_referenced()
                        and not sym.is_local()
                        and not sym.is_imported()
                        and nm not in valid_globals
                    ):
                        raise PolicyValidationError(
                            f"Undefined global symbol '{nm}' at module level in {filename}"
                        )
                else:
                    if (
                        sym.is_global()
                        and sym.is_referenced()
                        and nm not in valid_globals
                    ):
                        scope_nm = tbl.get_name()
                        raise PolicyValidationError(
                            f"Undefined symbol '{nm}' in {filename}::{scope_nm}"
                        )
            for child in tbl.get_children():
                _check_table(child, is_root=False)

        _check_table(top_st, is_root=True)


def validate_cross_module_contracts(
    policy_code: str, skills: dict[str, str] | None = None
) -> None:
    """Checks static cross-module `skills.*` imports, signatures, and `self.*` calls."""
    skills_map: dict[str, str] = {}
    for raw_k, raw_v in (skills or {}).items():
        nk = normalize_skill_key(raw_k)
        if nk:
            skills_map[nk] = raw_v
    known_keys = set(skills_map.keys())
    pkg_names = {k.split("/", 1)[0] for k in known_keys if "/" in k}
    parsed_skills: dict[str, ast.Module] = {}
    skill_fn_sigs: dict[
        str, dict[str, tuple[list[str], int, int, bool, bool, set[str], set[str]]]
    ] = {}

    for s_name, s_src in skills_map.items():
        if not str(s_src or "").strip():
            continue
        rel_fn = skill_key_to_relpath(s_name)
        try:
            s_tree = ast.parse(s_src, filename=rel_fn)
        except SyntaxError as exc:
            raise PolicyValidationError(
                f"SyntaxError in {rel_fn} line {exc.lineno}: {exc.msg}"
            ) from exc
        parsed_skills[s_name] = s_tree
        fn_map: dict[
            str, tuple[list[str], int, int, bool, bool, set[str], set[str]]
        ] = {}
        for node in s_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pos_param_names = [a.arg for a in node.args.posonlyargs] + [
                    a.arg for a in node.args.args
                ]
                pos_args = len(pos_param_names)
                req_pos = max(0, pos_args - len(node.args.defaults))
                has_varargs = node.args.vararg is not None
                has_kwargs = node.args.kwarg is not None
                req_kwonly = {
                    a.arg
                    for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults)
                    if d is None
                }
                kw_names = {a.arg for a in (node.args.args + node.args.kwonlyargs)}
                fn_map[node.name] = (
                    pos_param_names,
                    req_pos,
                    pos_args,
                    has_varargs,
                    has_kwargs,
                    kw_names,
                    req_kwonly,
                )
        skill_fn_sigs[s_name] = fn_map

    skill_exports_cache: dict[str, set[str]] = {}

    def _collect_skill_exports(
        mod_name: str, _visited: set[str] | None = None
    ) -> set[str]:
        if mod_name in skill_exports_cache:
            return skill_exports_cache[mod_name]
        visited = set(_visited or set())
        if mod_name in visited:
            return set()
        visited.add(mod_name)
        s_tree = parsed_skills.get(mod_name)
        if s_tree is None:
            return set()
        exports: set[str] = set()
        sig_map = skill_fn_sigs.setdefault(mod_name, {})
        for node in s_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                exports.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    _add_assign_target_names(tgt, exports)
            elif isinstance(node, ast.AnnAssign):
                _add_assign_target_names(node.target, exports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                src_mod = str(node.module)
                if src_mod.startswith("skills."):
                    dep_mod = resolve_skill_import(src_mod, known_keys)
                    dep_exports = _collect_skill_exports(dep_mod, visited)
                    dep_sigs = skill_fn_sigs.get(dep_mod, {})
                    for al in node.names:
                        if al.name == "*":
                            exports |= dep_exports
                            for k_fn, v_sig in dep_sigs.items():
                                sig_map.setdefault(k_fn, v_sig)
                        else:
                            bound = al.asname or al.name
                            if al.name in dep_exports:
                                exports.add(bound)
                            if al.name in dep_sigs:
                                sig_map.setdefault(bound, dep_sigs[al.name])
                else:
                    for al in node.names:
                        if al.name != "*":
                            exports.add(al.asname or al.name)
            elif isinstance(node, ast.Import):
                for al in node.names:
                    exports.add(al.asname or al.name.split(".")[0])
        skill_exports_cache[mod_name] = exports
        return exports

    for mod_k in list(parsed_skills.keys()):
        _collect_skill_exports(mod_k)

    try:
        p_tree = ast.parse(policy_code or "", filename="policy.py")
    except SyntaxError as exc:
        raise PolicyValidationError(
            f"SyntaxError in policy.py line {exc.lineno}: {exc.msg}"
        ) from exc

    modules_to_check: list[tuple[str, ast.Module]] = [("policy.py", p_tree)] + [
        (skill_key_to_relpath(k), v) for k, v in parsed_skills.items()
    ]

    from lox.lang.bundle import extract_skill_imports

    for fname, tree in modules_to_check:
        imp_info = extract_skill_imports(tree, known_keys, pkg_names=pkg_names)
        missing_mods = list(imp_info.missing_refs)
        for rk in sorted(imp_info.referenced_keys - known_keys):
            missing_mods.append(skill_key_to_module(rk))
        if missing_mods:
            raise PolicyValidationError(
                f"Cross-module error in {fname}: imports missing skill module '{missing_mods[0]}'."
            )
        for s_mod, sym_name in imp_info.direct_symbols.values():
            if s_mod in parsed_skills:
                mod_exports = _collect_skill_exports(s_mod)
                if sym_name not in mod_exports:
                    raise PolicyValidationError(
                        f"Cross-module error in {fname}: '{skill_key_to_module(s_mod)}' has no symbol '{sym_name}'."
                    )
        module_aliases: dict[str, str] = dict(imp_info.module_aliases)
        direct_imports: dict[str, tuple[str, str]] = dict(imp_info.direct_symbols)

        for node, shadowed in _walk_with_shadowed(tree):
            if not isinstance(node, ast.Call):
                continue
            target: tuple[str, str] | None = None
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in direct_imports
                and node.func.id not in shadowed
            ):
                target = direct_imports[node.func.id]
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in module_aliases
                and node.func.value.id not in shadowed
            ):
                target = (module_aliases[node.func.value.id], node.func.attr)
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Attribute)
                and isinstance(node.func.value.value, ast.Attribute)
                and isinstance(node.func.value.value.value, ast.Name)
                and node.func.value.value.value.id == "skills"
                and "skills" not in shadowed
            ):
                s_mod = f"{node.func.value.value.attr}/{node.func.value.attr}"
                target = (s_mod, node.func.attr)
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Attribute)
                and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "skills"
                and "skills" not in shadowed
            ):
                target = (node.func.value.attr, node.func.attr)
            if target is None:
                continue
            s_mod, fn_name = target
            sig = skill_fn_sigs.get(s_mod, {}).get(fn_name)
            if sig is None:
                continue
            (
                pos_param_names,
                req_pos,
                max_pos,
                has_varargs,
                has_kwargs,
                kw_names,
                req_kwonly,
            ) = sig
            if any(isinstance(a, ast.Starred) for a in node.args) or any(
                k.arg is None for k in node.keywords
            ):
                continue
            n_pos = len(node.args)
            kw_passed = {k.arg for k in node.keywords if k.arg is not None}
            if not has_varargs and n_pos > max_pos:
                raise PolicyValidationError(
                    f"Call contract error in {fname} (line {getattr(node, 'lineno', '?')}): "
                    f"skills.{s_mod}.{fn_name}() accepts at most {max_pos} positional args, got {n_pos}."
                )
            if not has_kwargs:
                unknown_kws = kw_passed - kw_names
                if unknown_kws:
                    raise PolicyValidationError(
                        f"Call contract error in {fname} (line {getattr(node, 'lineno', '?')}): "
                        f"skills.{s_mod}.{fn_name}() got unexpected keyword argument(s): {sorted(unknown_kws)}."
                    )
            req_pos_names = pos_param_names[:req_pos]
            missing_pos = [
                p
                for idx_p, p in enumerate(req_pos_names)
                if idx_p >= n_pos and p not in kw_passed
            ]
            missing_kwonly = sorted(req_kwonly - kw_passed)
            if missing_pos or missing_kwonly:
                raise PolicyValidationError(
                    f"Call contract error in {fname} (line {getattr(node, 'lineno', '?')}): "
                    f"skills.{s_mod}.{fn_name}() missing required argument(s): {missing_pos + missing_kwonly}."
                )
