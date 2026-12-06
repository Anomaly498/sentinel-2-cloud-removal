
from pathlib import Path
import h5py
import json

checkpoints = [
    Path("checkpoints/model_noSARcarl.hdf5"),
    Path("checkpoints/model_noSARplain.hdf5"),
]

for checkpoint in checkpoints:

    print("\n" + "=" * 75)
    print("CHECKPOINT:", checkpoint.name)
    print("=" * 75)

    if not checkpoint.exists():
        print("File not found")
        continue

    with h5py.File(checkpoint, "r") as f:

        print("\nROOT ATTRIBUTES:")

        for key in f.attrs:
            value = f.attrs[key]

            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")

            if key == "model_config":
                try:
                    config = json.loads(value)

                    print("\nMODEL CONFIG FOUND")
                    print("Model class:", config.get("class_name"))

                    layers = config.get(
                        "config", {}
                    ).get("layers", [])

                    for layer in layers:
                        if layer.get("class_name") == "Conv2D":
                            cfg = layer.get("config", {})
                            print(
                                cfg.get("name"),
                                "| filters:", cfg.get("filters"),
                                "| kernel:", cfg.get("kernel_size"),
                                "| activation:", cfg.get("activation")
                            )

                except Exception as error:
                    print("Could not parse model config:", error)

            else:
                print(key, ":", str(value)[:200])

        print("\nCONVOLUTION WEIGHT DATASETS:")

        def inspect(name, obj):

            if not isinstance(obj, h5py.Dataset):
                return

            if "conv2d_" in name.lower():
                print(
                    f"{name} | shape={obj.shape} | dtype={obj.dtype}"
                )

        f.visititems(inspect)

print("\nCheckpoint inspection completed.")
