"""Apply the DataLoader fix to reseed_hp_finalists.py in place.

Run from the project root on the VM:
    python patch_reseed_fix.py
Writes reseed_hp_finalists.py.bak first. Safe to run twice (it detects an
already-patched file).
"""
import shutil
import sys

PATH = "reseed_hp_finalists.py"
src = open(PATH, encoding="utf-8").read()
orig = src

if "train_loader, val_loader, test_loader = make_dataloaders(" in src:
    print("already patched - nothing to do")
    sys.exit(0)

# 1) make_dataloaders returns loaders, not datasets
src = src.replace(
    "            train_ds, val_ds, test_ds = make_dataloaders(",
    "            # make_dataloaders() returns *loaders*, not datasets.\n"
    "            train_loader, val_loader, test_loader = make_dataloaders(",
    1,
)

# 2) hand the loaders to train_model under the right names
src = src.replace(
    "                train_loader=train_ds,\n"
    "                val_loader=val_ds,",
    "                train_loader=train_loader,\n"
    "                val_loader=val_loader,",
    1,
)

# 3) do not wrap the test loader in a second DataLoader
src = src.replace(
    "            test_loader = DataLoader(\n"
    "                test_ds, batch_size=cfg[\"batch_size\"], shuffle=False,\n"
    "                num_workers=args.num_workers,\n"
    "            )\n"
    "            # Aggregate metrics + nitrate-only aggregate (*_nit) + per-target",
    "            # test_loader already is a DataLoader - do not wrap it again.\n"
    "            # train_model() restores the best-val-loss weights, so these metrics\n"
    "            # describe the same checkpoint the tuning objective selected.\n"
    "            # Aggregate metrics + nitrate-only aggregate (*_nit) + per-target",
    1,
)

# 4) drop the now unused imports
src = src.replace("import torch\nfrom torch.utils.data import DataLoader\n", "", 1)

checks = [
    "train_loader, val_loader, test_loader = make_dataloaders(",
    "train_loader=train_loader,",
    "test_loader already is a DataLoader",
    "DataLoader(" not in src.split("def main(")[1],
]
if not all(checks) or src == orig:
    sys.exit("PATCH FAILED - file left unchanged. Compare against HEAD with:\n"
             "    git diff reseed_hp_finalists.py")

shutil.copy(PATH, PATH + ".bak")
open(PATH, "w", encoding="utf-8").write(src)
print("patched; backup at reseed_hp_finalists.py.bak")
