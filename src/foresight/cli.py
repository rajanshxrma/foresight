"""ForeSight command-line interface."""

import click

from foresight.data import load_co2_monthly


@click.group()
def main() -> None:
    """ForeSight — CO2 forecasting model comparison."""


@main.command("fetch-data")
def fetch_data() -> None:
    """Verify the bundled Mauna Loa CO2 dataset loads and print a summary.

    There is nothing to download -- the data ships inside statsmodels -- so
    this command exists to make that fact checkable from the CLI rather than
    only from a README claim.
    """
    monthly = load_co2_monthly()
    click.echo(f"loaded {len(monthly)} monthly observations")
    click.echo(f"range: {monthly.index.min().date()} to {monthly.index.max().date()}")
    click.echo(f"ppm range: {monthly.min():.2f} to {monthly.max():.2f}")


if __name__ == "__main__":
    main()
