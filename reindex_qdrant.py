"""Inspect published corpora, or explicitly rebuild a single tenant in Qdrant."""

import argparse
import sys
from pathlib import Path

from core_logic import _tenants_root, get_tenant_paths, reindex_database, verify_data_consistency_core
from corpus_store import CorpusError
from model_config import ModelConfigError, embedding_info, embedding_params, llm_config
from vector_store import VectorSchemaError


def _tenants():
    root = Path(_tenants_root())
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if not path.is_dir() or path.is_symlink():
                continue
            try:
                paths = get_tenant_paths(path.name)
            except ValueError:
                continue
            if paths.signature() or paths.source_names():
                yield path.name


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check Qdrant and local corpus metadata. Read-only by default.")
    parser.add_argument("--tenant", help="Tenant ID. Defaults to checking all local corpora.")
    parser.add_argument("--apply", action="store_true", help="Publish new vectors for one tenant. Calls embedding service.")
    parser.add_argument("--from-files", action="store_true", help="Reparse the source files and regenerate questions with the LLM.")
    parser.add_argument("--chunk-sizes", type=int, nargs="+", help="Chunk sizes for --from-files (default 1000).")
    args = parser.parse_args(argv)
    if args.apply and not args.tenant:
        parser.error("--apply requires --tenant")
    if args.chunk_sizes and (not args.from_files or min(args.chunk_sizes) < 1):
        parser.error("--chunk-sizes requires --from-files and positive integers")

    failed = False
    tenants = [args.tenant] if args.tenant else list(_tenants())
    if not tenants:
        print("No local corpora found.")
    for tenant in tenants:
        try:
            paths = get_tenant_paths(tenant)
            folder = Path(paths.tenant_dir)
            if not folder.is_dir() or folder.is_symlink():
                raise CorpusError("No local tenant directory.")
            print(f"[{tenant}] {len(paths.source_names())} source file(s)")
            if args.apply:
                if not embedding_info()["configured"]:
                    raise ModelConfigError("Configure the embedding service before rebuilding.")
                if args.from_files and not llm_config().configured:
                    raise ModelConfigError("Configure the LLM before regenerating questions.")
                reindex_database(
                    tenant, embedding_params(), from_sources=args.from_files,
                    chunk_sizes=args.chunk_sizes or [1000],
                )
                print("Published new corpus snapshot.")
            for line in verify_data_consistency_core(tenant):
                print(line)
                failed |= line.startswith(("Error:", "Warning:"))
        except (CorpusError, ModelConfigError, VectorSchemaError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            failed = True
        except Exception as exc:
            print(f"Error: {type(exc).__name__}. Check tenant, services and server configuration.", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
