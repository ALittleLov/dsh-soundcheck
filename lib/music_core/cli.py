import argparse
import json
from .core import DATA_ROOT, MusicCore

def main():
    parser = argparse.ArgumentParser(description="Local Music Core knowledge query prototype")
    parser.add_argument("--package", default=str(DATA_ROOT))
    parser.add_argument("--include-draft", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    q = sub.add_parser("search")
    q.add_argument("query")
    q.add_argument("--domain", action="append", default=[])
    q.add_argument("--type", action="append", default=[])
    q.add_argument("--limit", type=int, default=8)
    q.add_argument("--strict-abstention", action="store_true", help="Suppress low-coverage lexical candidates and abstain if no adequate match remains.")
    q.add_argument("--min-lexical-coverage", type=float, default=0.4)

    g = sub.add_parser("get")
    g.add_argument("record_id")

    r = sub.add_parser("related")
    r.add_argument("record_id")
    r.add_argument("--relation", action="append", default=[])

    args = parser.parse_args()
    try:
        core = MusicCore(args.package)

        if args.command == "search":
            result = core.search_knowledge(
                args.query,
                filters={"domains":args.domain,"record_types":args.type},
                max_results=args.limit,
                include_draft=args.include_draft,
                abstain_on_low_coverage=args.strict_abstention,
                min_lexical_coverage=args.min_lexical_coverage,
            )
        elif args.command == "get":
            result = core.get_record(args.record_id, include_draft=args.include_draft)
        else:
            result = core.get_related(args.record_id, args.relation, include_draft=args.include_draft)
    except (KeyError, PermissionError, ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))

    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
