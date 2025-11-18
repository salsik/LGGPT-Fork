# validate_rico_with_dataloader.py
import os
from torch.utils.data import Dataset, DataLoader
import argparse

"""
This script:
1) Builds a small PyTorch Dataset that returns ONLY the first bbox item
   from each RICO .txt annotation file (so one dataset item per file).
2) Uses a DataLoader to iterate through those items (batch_size=1) and
   prints/collects malformed files.
3) Shows how to switch to full-batch loading with a safe collate_fn
   (provided below) after first-element validation succeeds.
"""

def parse_first_label_from_file(path):
    """
    Return (name, x, y, w, h, img_w, img_h) on success
    or raise ValueError("...") on malformed file.
    """
    txt = open(path, "r", encoding="utf-8").read().strip()
    if not txt:
        raise ValueError("empty file")

    parts = txt.split(";")
    #print("parsts",parts)
    # Basic expectations: at least [N ; label1 ; ... ; W,H ; mode]
    if len(parts) < 3:
        raise ValueError(f"too few parts ({len(parts)})")

    # First token should be a number indicating number of elements OR some files may use different header.
    # We'll try to robustly handle both: if first token is int, use that; else assume first token is num_elements anyway.
    try:
        num_elems = int(parts[1])
        labels = parts[1:1+num_elems]
        tail = parts[1+num_elems:]
        print("num _elem:",num_elems)
        print("labels:",labels)
        print("tail:",tail)
    except Exception:
        print("exception in parsing num_elems")
        # fallback: assume everything except last two tokens are labels
        labels = parts[1:-2]
        tail = parts[-2:]

    if len(labels) == 0:
        raise ValueError("no labels parsed")

    first_label = labels[0].strip()
    items = first_label.split(",")
    if len(items) != 5:
        raise ValueError(f"label does not have 5 comma-separated fields: '{first_label}'")

    name = items[0].strip()
    try:
        x = float(items[1]); y = float(items[2])
        w = float(items[3]); h = float(items[4])
    except Exception as e:
        raise ValueError(f"non-numeric bbox: '{first_label}' ({e})")

    # parse image size from tail (expect last-but-one to be "W,H")
    if len(tail) >= 1:
        wh = tail[-2] if len(tail) >= 2 else tail[-1]
    else:
        raise ValueError("missing image width/height info")

    try:
        img_w, img_h = [float(v) for v in wh.split(",")]
    except Exception:
        raise ValueError(f"invalid image size pair: '{wh}'")

    # sanity checks
    if w <= 0 or h <= 0:
        raise ValueError(f"non-positive bbox size: w={w}, h={h}")

    return name, x, y, w, h, img_w, img_h


class RicoFirstElemDataset(Dataset):
    """One dataset item per annotation file — returns only the first label parsed."""
    def __init__(self, folder):
        self.folder = folder
        files = sorted([f for f in os.listdir(folder) if f.endswith(".txt")])
        self.files = [os.path.join(folder, f) for f in files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        try:
            parsed = parse_first_label_from_file(path)
            return {
                "index": idx,
                "path": path,
                "first_label": parsed  # tuple(name,x,y,w,h,img_w,img_h)
            }
        except Exception as e:
            # return dict with error info to let collate/sampler see it
            return {
                "index": idx,
                "path": path,
                "error": str(e)
            }


def first_elem_collate(batch):
    """
    Collate function for first-element loader: simply returns batch as list.
    We'll handle the error items in the loop.
    """
    return batch


def safe_test_collate_fn(batch):
    """
    Example safe collate for your full-batch mode (skips None / bad items).
    Adjust to match your original collate structure.
    """
    # Filter out items marked as error
    batch = [b for b in batch if (b is not None and not isinstance(b, dict) or (isinstance(b, dict) and "error" not in b))]
    if len(batch) == 0:
        return None

    # Here we assume that when switching to full loader, dataset returns tuples
    # like (prompt, labels, layout_types, ..., pad_item). This is just an example.
    # Replace with your exact logic when you switch to full-batch validation.
    # For now we return the list so you can see contents.
    return batch


def run_first_element_validation(folder, batch_size=1, num_workers=0):
    dataset = RicoFirstElemDataset(folder)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=first_elem_collate)

    bad_files = []
    good_count = 0
    total = len(dataset)

    for i, batch in enumerate(loader):
        # batch is a list of dicts (length=batch_size)
        
        print("batch : ",batch)
        for item in batch:
            idx = item.get("index")
            path = item.get("path")
            if "error" in item:
                print(f"[BAD] idx={idx} file={os.path.basename(path)} → {item['error']}")
                bad_files.append((idx, path, item["error"]))
            else:
                name, x, y, w, h, img_w, img_h = item["first_label"]
                print(f"[OK ] idx={idx} file={os.path.basename(path)} first_label=({name},{x},{y},{w},{h}) img=({img_w},{img_h})")
                good_count += 1

    print("SUMMARY: total_files=", total, "good=", good_count, "bad=", len(bad_files))
    if bad_files:
        print("\nBad files (first 20):")
        for b in bad_files[:20]:
            print(b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate RICO .txt files using PyTorch DataLoader (first label only).")
    parser.add_argument("--folder", "-f", required=True, help="Path to folder containing .txt annotation files")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    run_first_element_validation(args.folder, batch_size=args.batch_size, num_workers=args.num_workers)
