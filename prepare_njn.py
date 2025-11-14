import os
import shutil
import argparse
import random

def split_dataset(src_dir, out_dir, train_ratio, val_ratio, test_ratio):
    # Loop over all class folders inside src_dir (normal, jaundiced, rash, healthy, etc.)
    classes = [d for d in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, d))]
    
    for cls in classes:
        class_path = os.path.join(src_dir, cls)

        # Accept only image files
        images = [f for f in os.listdir(class_path) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]

        if len(images) == 0:
            print(f"⚠️ No valid images found in {cls}, skipping...")
            continue

        random.shuffle(images)
        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        n_test = n_total - n_train - n_val

        print(f"✅ {cls}: {n_total} images -> ({n_train} train, {n_val} val, {n_test} test)")

        # Create train/val/test directories
        for split_name, split_files in zip(
            ["train", "val", "test"],
            [images[:n_train], images[n_train:n_train+n_val], images[n_train+n_val:]]
        ):
            split_dir = os.path.join(out_dir, split_name, cls)
            os.makedirs(split_dir, exist_ok=True)
            for fname in split_files:
                shutil.copy(os.path.join(class_path, fname), os.path.join(split_dir, fname))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, required=True, help="Source dataset folder")
    parser.add_argument("--out", type=str, required=True, help="Output dataset folder")
    parser.add_argument("--train", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--val", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--test", type=float, default=0.1, help="Test split ratio")
    args = parser.parse_args()

    split_dataset(args.src, args.out, args.train, args.val, args.test)
