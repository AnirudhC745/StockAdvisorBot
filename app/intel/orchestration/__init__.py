"""Orchestration: the sweep pipeline (engines -> join -> score -> persist).

Engine dependency DAGs and a dedicated parallel executor module arrive when
an engine actually declares a dependency (until then the registry order IS
the topological order, and engines parallelize internally) — see ADR 0008.
"""
