"""Draw the annotated MLII and V1 signal around the worked record-101 error."""
import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import wfdb

from audit_mitbih import WINDOW_AFTER, WINDOW_BEFORE


def plot_case(data, output):
    center = 135299
    start, stop = center - 660, center + 218
    base = str(data / "101")
    trace = wfdb.rdrecord(base, sampfrom=start, sampto=stop, channel_names=["MLII", "V1"])
    marks = wfdb.rdann(base, "atr", sampfrom=start, sampto=stop)
    if list(zip(marks.sample, marks.symbol)) != [(134721, "N"), (135105, "N"), (center, "A")]:
        raise ValueError("Unexpected reference annotations")
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    axes = fig.subplots(2, sharex=True, sharey=True)
    t = (np.arange(start, stop) - center) / trace.fs
    for i, ax in enumerate(axes):
        ax.axvspan(-WINDOW_BEFORE / trace.fs, WINDOW_AFTER / trace.fs, color="#d9efeb")
        ax.plot(t, trace.p_signal[:, i], color="#194857", lw=1)
        for sample, symbol in zip(marks.sample, marks.symbol):
            x = (sample - center) / trace.fs
            ax.axvline(x, color="#98512c", ls="--", lw=0.8)
            if i == 0:
                ax.text(x + 0.015, 0.88, symbol, transform=ax.get_xaxis_transform())
        ax.set_ylabel(f"{trace.sig_name[i]} ({trace.units[i]})")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Shading marks the 216 positions used for the waveform input", fontsize=10, loc="left")
    axes[-1].set_xlabel("Time from the reference A beat (s)")
    axes[-1].set_xlim(t[0], t[-1])
    fig.suptitle("Record 101 | The previous beat falls outside the crop")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mitdb"))
    parser.add_argument("--output", type=Path, default=Path("outputs/error-audit/record101-context.png"))
    plot_case(**vars(parser.parse_args()))
