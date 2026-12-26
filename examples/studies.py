"""What the study scripts beside this file share."""

import argparse

import numpy as np


def chosen(doc, names, **options):
    """The command line of a study script, ``study`` being all ``names`` if none is given.

    ``options`` are further flags by their defaults.
    """
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("study", nargs="*", help=f"any of {', '.join(names)}")
    for name, value in options.items():
        parser.add_argument(f"--{name}", type=type(value), default=value)
    args = parser.parse_args()
    if unknown := set(args.study) - set(names):
        parser.error(f"unknown study {', '.join(sorted(unknown))}")
    args.study = args.study or list(names)
    return args


def burst(machine, duration, streamer=None):
    """One burst from a bus reservoir at the driver's voltage and a cold channel."""
    x0 = np.zeros(machine.network.size)
    x0[-1] = machine.driver.bus
    return machine.run(duration, x0=x0, streamer=streamer)
