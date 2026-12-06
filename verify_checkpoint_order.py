
from pathlib import Path
import re
import h5py

checkpoint = Path("checkpoints/model_noSARcarl.hdf5")

with h5py.File(checkpoint, "r") as f:

    raw_names = f.attrs["layer_names"]

    layer_names = [
        name.decode("utf-8") if isinstance(name, bytes) else str(name)
        for name in raw_names
    ]

    print("KERAS MODEL LAYER ORDER")
    print("=" * 65)

    for index, name in enumerate(layer_names):
        print(f"{index:02d}: {name}")

    convolution_names = [
        name for name in layer_names
        if re.fullmatch(r"conv2d_\d+", name)
    ]

    print("\nCONVOLUTION EXECUTION ORDER")
    print("=" * 65)

    numbers = []

    for name in convolution_names:

        number = int(name.split("_")[-1])
        numbers.append(number)

        datasets = []

        def collect(path, obj):
            if isinstance(obj, h5py.Dataset):
                datasets.append((path, obj.shape))

        f[name].visititems(collect)

        print(f"\n{name}")

        for path, shape in datasets:
            print(f"  {path}: {shape}")

    expected = list(range(1, 35))

    print("\nORDER VALIDATION")
    print("=" * 65)
    print("Convolution count:", len(numbers))
    print("Expected count: 34")
    print("Sequential numbering:", numbers == expected)

    if numbers == expected:
        print("RESULT: Keras layer_names lists conv2d_1 through conv2d_34 in order.")
    else:
        print("RESULT: Layer order needs further investigation.")
