"""ForeSight command-line interface."""

import click


@click.group()
def main() -> None:
    """ForeSight — CO2 forecasting model comparison."""


if __name__ == "__main__":
    main()
