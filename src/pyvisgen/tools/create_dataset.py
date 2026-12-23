import rich_click as click

from pyvisgen.dataset import SimulateDataSet
from pyvisgen.io import Config
from pyvisgen.utils.carbon_tracking import carbontracker


@click.command()
@click.argument(
    "configuration_path",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--mode",
    type=click.Choice(
        [
            "simulate",
            "gridding",
        ],
        case_sensitive=False,
    ),
    default="gridding",
)
@click.option(
    "-k",
    "--key",
    required=False,
    type=str,
    default="y",
    help="Key under which the images are stored in the input HDF5 files",
)
@click.option(
    "--num_images",
    required=False,
    type=int,
    default=None,
    help="""
        Number of images in all bundles combined.
        Will skip the automatic count.
    """,
)
@click.option(
    "-p",
    "--multiprocess",
    required=False,
    help="""
        Number of processes to run in parallel while
        sampling and testing parameters. If -1 or
        'all', will use all available cores.
    """,
)
@click.option(
    "-s",
    "--stokes",
    required=False,
    type=str,
    default="I",
    help="""Stokes component to grid/simulate.""",
)
def main(
    configuration_path: str | click.Path,
    mode: str,
    key: str = "x",
    date_fmt="%d-%m-%Y %H:%M:%S",
    num_images: int | None = None,
    multiprocess: int | str = 1,
    stokes: str = "I",
):
    """Dataset creation CLI tool of pyvisgen."""
    config = Config.from_toml(configuration_path)  # ty:ignore[invalid-argument-type]

    with carbontracker(config=config):
        if mode == "simulate":
            SimulateDataSet.from_config(
                config,
                image_key=key,
                grid=False,
                date_fmt=date_fmt,
                num_images=num_images,
                multiprocess=multiprocess,
            )
        if mode == "gridding":
            SimulateDataSet.from_config(
                config,
                image_key=key,
                grid=True,
                date_fmt=date_fmt,
                num_images=num_images,
                multiprocess=multiprocess,
            )


if __name__ == "__main__":
    main()
