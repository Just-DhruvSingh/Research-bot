import argparse
import sys

from ingest_utils import project_root

ROOT = project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    from app.ingestion import ingest_documents
    from app.utils import configure_logging

    parser = argparse.ArgumentParser(description="Ingest documents into Qdrant")
    parser.add_argument("--docs-path", default=None, help="Path to documents folder")
    args = parser.parse_args()

    configure_logging()
    ingest_documents(args.docs_path)


if __name__ == "__main__":
    main()
