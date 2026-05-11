import csv
from pathlib import Path
import sys

# ── config ────────────────────────────────────────────────────────────
LOG_FILE = "training_log_dual_stream.csv"   # change if needed
# ──────────────────────────────────────────────────────────────────────

log_path = Path(LOG_FILE)
if not log_path.exists():
    # fallback: try generic name
    log_path = Path("training_log.csv")
if not log_path.exists():
    print(f"❌ Error: Could not find {LOG_FILE} or training_log.csv")
    sys.exit(1)

print(f"📋 Checking log file: {log_path}\n")

# ── read and validate CSV ─────────────────────────────────────────────
row_count = 0
error_count = 0
columns = set()
missing_required = []

with open(log_path, newline="") as f:
    reader = csv.DictReader(f)
    
    if reader.fieldnames is None:
        print("❌ Error: CSV file is empty or has no headers")
        sys.exit(1)
    
    columns = set(reader.fieldnames)
    print(f"✓ Columns found: {', '.join(sorted(columns))}\n")
    
    # check required columns
    required = {"epoch", "train_loss", "val_loss"}
    missing_required = required - columns
    if missing_required:
        print(f"❌ Missing required columns: {missing_required}")
        sys.exit(1)
    
    print("── Row Validation ────────────────────────────────────────")
    for idx, row in enumerate(reader, 1):
        row_count = idx
        try:
            epoch = int(row["epoch"])
            train_loss = float(row["train_loss"])
            val_loss = float(row["val_loss"])
            
            # check for NaN or inf
            if str(train_loss).lower() in ("nan", "inf", "-inf"):
                print(f"⚠️  Row {idx}: train_loss is {train_loss}")
                error_count += 1
            if str(val_loss).lower() in ("nan", "inf", "-inf"):
                print(f"⚠️  Row {idx}: val_loss is {val_loss}")
                error_count += 1
            
            # optional metrics
            if "abs_rel" in row and row["abs_rel"]:
                try:
                    float(row["abs_rel"])
                except ValueError:
                    print(f"⚠️  Row {idx}: invalid abs_rel value '{row['abs_rel']}'")
                    error_count += 1
            
        except (ValueError, KeyError) as e:
            print(f"❌ Row {idx}: {e}")
            error_count += 1

print(f"✓ Processed {row_count} rows\n")

# ── summary ───────────────────────────────────────────────────────────
print("── Summary ───────────────────────────────────────────────────")
print(f"  File        : {log_path}")
print(f"  Total rows  : {row_count}")
print(f"  Errors      : {error_count}")
if error_count == 0:
    print(f"  Status      : ✓ Log file is valid")
else:
    print(f"  Status      : ⚠️  {error_count} issue(s) found")
print("──────────────────────────────────────────────────────────────")
