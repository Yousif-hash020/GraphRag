
import argparse

from github_graphrag.ingestion.github_loader import (
    clone_repository,
)

from github_graphrag.ingestion.file_scanner import (
    scan_repository_report,
)


def format_size(size_bytes: int) -> str:

    if size_bytes < 1024:
        return f"{size_bytes} B"

    if size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.2f} KB"

    if size_bytes < 1024 ** 3:
        return f"{size_bytes / (1024 ** 2):.2f} MB"

    return f"{size_bytes / (1024 ** 3):.2f} GB"


def main():

    parser = argparse.ArgumentParser(
        description="Universal GitHub Repository Ingestion"
    )

    parser.add_argument(
        "repository_url",
        help="Public GitHub repository URL",
    )

    args = parser.parse_args()

    print("\n======================================")
    print(" UNIVERSAL GITHUB GRAPHRAG")
    print(" REPOSITORY INGESTION PIPELINE")
    print("======================================\n")

    # STEP 1: Clone repository

    print("[1/3] Repository cloning...")

    repository_path = clone_repository(
        args.repository_url
    )

    # STEP 2: Scan repository

    print("\n[2/3] Scanning repository...")

    result = scan_repository_report(repository_path)

    # STEP 3: Display report

    print("\n[3/3] Generating ingestion report...")

    print("\n======================================")
    print("          INGESTION REPORT")
    print("======================================")

    print(f"\nRepository: {repository_path.name}")

    print(f"Local path: {repository_path}")

    print("\n--- FILE STATISTICS ---")

    print(f"Files inspected: {result.scanned_files}")

    print(f"Files included: {len(result.files)}")

    print(f"Files filtered: {result.excluded_files}")

    print(f"Symlinks skipped: {result.skipped_symlinks}")

    print(f"Unreadable files: {result.unreadable_files}")

    print("\n--- SIZE STATISTICS ---")

    print(
        "Inspected file size:",
        format_size(result.scanned_size_bytes),
    )

    print(
        "Included file size:",
        format_size(result.included_size_bytes),
    )

    print("\n--- FILE EXTENSIONS ---")

    for extension, count in result.extension_counts.items():

        print(f"{extension}: {count}")

    print("\n--- FIRST 20 SUPPORTED FILES ---")

    for file in result.files[:20]:

        print(
            f"{file.relative_path} | "
            f"{file.extension or '[no extension]'} | "
            f"{format_size(file.size_bytes)}"
        )

    if len(result.files) > 20:

        print(
            f"\n... and {len(result.files) - 20} more files"
        )

    print("\n======================================")
    print(" REPOSITORY INGESTION COMPLETED")
    print("======================================\n")


if __name__ == "__main__":
    main()
