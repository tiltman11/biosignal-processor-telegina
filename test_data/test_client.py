"""При запущенном сервере: python test_data/test_client.py"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import requests

URL = "http://127.0.0.1:8000/analyze"
DATA = Path(__file__).with_name("raw_signal.txt")


def post(name, data, expected=200, **params):
    r = requests.post(URL, files={"file": (name, data)}, params=params, timeout=15)
    assert r.status_code == expected, r.text[:200]
    assert r.json()["status"] == ("success" if expected == 200 else "error")
    return r.json()


def main():
    raw = DATA.read_bytes()
    d = post(DATA.name, raw)
    f = d["calculated_features"]
    peaks = d["detected_events"]
    assert peaks == [150, 375, 600, 825, 1050, 1275]
    y = np.array(d["filtered_signal"])
    assert len(y) == len(d["raw_signal"]) == 1500
    assert f["odd_indices"] == peaks[::2] and f["even_indices"] == peaks[1::2]
    delta = y[peaks[1::2]] - y[peaks[::2]]
    np.testing.assert_allclose(delta, f["pair_differences"])
    np.testing.assert_allclose(delta.mean(), f["mean_alternans"])
    assert np.all(abs(delta - .2) < .03)
    csv = "\n".join(f"{i},{v}" for i, v in enumerate(d["raw_signal"]))
    assert post("a.csv", csv, column=1)["detected_events"] == peaks
    assert post("a.txt", raw, fs=300)["fs"] == 300
    assert post("a.txt", "0\n"*100)["calculated_features"]["mean_alternans"] is None
    short = post("a.txt", b"\n".join(raw.splitlines()[:1150]))
    assert len(short["detected_events"]) == 5
    assert len(short["calculated_features"]["pair_differences"]) == 2
    for name, data in [("a.txt", ""), ("a.csv", "NaN"), ("a.bin", raw)]:
        post(name, data, 400)
    post("a.txt", raw, 422, fs=200)
    print("Проверки пройдены", f)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, layout="constrained")
    t = np.arange(len(y))/d["fs"]
    for ax, signal, title in zip(axes, [np.array(d["raw_signal"]), y],
                                 ["Исходная ЭКГ", "После фильтрации"]):
        ax.plot(t, signal, color="#264566", lw=1)
        for idx, label, marker, color in [(peaks[::2], "Нечётные R", "o", "#008477"),
                                         (peaks[1::2], "Чётные R", "^", "#c24416")]:
            ax.scatter(t[idx], signal[idx], marker=marker, color=color, label=label, zorder=3)
        ax.set(ylabel="Амплитуда, мВ", xlim=(0, 6), ylim=(-.35, 1.48))
        ax.set_title(title, loc="left")
        ax.grid(alpha=.22)
    axes[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1), frameon=False)
    axes[1].set_xlabel("Время, с")
    fig.savefig(DATA.with_name("ecg.png"), dpi=220)
    plt.show()


if __name__ == "__main__":
    main()
