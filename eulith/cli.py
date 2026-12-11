import argparse
from eulith.core.utils import slice_csvdf

def main():
    """
    Main function for the command-line interface (CLI)

    """

    parser = argparse.ArgumentParser(description="eulith CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # sub-command for slicing csvs
    parser_slice_csvdf = subparsers.add_parser("slice_csvdf", help="Slice a CSV file according to the index")
    parser_slice_csvdf.add_argument("--path", "-p", type=str, help="Path to the input CSV file")
    parser_slice_csvdf.add_argument("--new_path", "-n", type=str, help="Path to the output sliced CSV file")
    parser_slice_csvdf.add_argument("--slice", "-s", type=int, nargs=2, help="Slice indices (start, end)")

    args = parser.parse_args()

    if args.command == "slice_csvdf":
        slice_csvdf(args.path, args.new_path, tuple(args.slice))


if __name__ == "__main__":
    main()