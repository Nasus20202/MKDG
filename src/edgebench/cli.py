import argparse

from edgebench import data, experiments


def main() -> None:
    parser = argparse.ArgumentParser(prog="edgebench", description="Edge detection comparison")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="download datasets and TEED weights into data/ and weights/")
    run = sub.add_parser("run", help="run experiments and write CSV files to results/")
    run.add_argument(
        "names",
        nargs="*",
        metavar="NAME",
        help=f"experiments to run (default: all): {', '.join(experiments.EXPERIMENTS)}",
    )
    sub.add_parser("figures", help="generate report figures and tables from results/")
    sub.add_parser("app", help="start the interactive comparison app")
    args = parser.parse_args()

    match args.command:
        case "download":
            data.download_all()
        case "run":
            for name in args.names or experiments.EXPERIMENTS:
                print(f"== {name}")
                experiments.EXPERIMENTS[name]()
        case "figures":
            from edgebench import figures

            figures.make_all()
        case "app":
            from edgebench import app

            app.run()


if __name__ == "__main__":
    main()
