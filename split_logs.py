import os
import re

LOG_FILE = "logs/pipeline.log"
OUTPUT_DIR = "logs/archived_runs"

def split_logs():
    if not os.path.exists(LOG_FILE):
        print(f"Log file {LOG_FILE} not found.")
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    current_run_lines = []
    run_timestamp = "unknown"
    run_id = "unknown"
    run_count = 0

    print(f"Processing {len(lines)} lines from {LOG_FILE}...")

    for line in lines:
        # Check for start of a new run
        # Usually starts with "Initializing MLflow Pipeline..." or loading config
        if "Initializing MLflow Pipeline..." in line:
            if current_run_lines:
                save_run(current_run_lines, run_timestamp, run_id, run_count)
                run_count += 1
                current_run_lines = []
                run_timestamp = "unknown"
                run_id = "unknown"
            
            # Extract timestamp from line: "2026-02-15 17:01:28,979 - PHYSICS - INFO - ..."
            match = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
            if match:
                run_timestamp = match.group(1).replace(" ", "_").replace(":", "-")

        # Capture Run ID if present
        if "Started Parent Run ID:" in line:
            match = re.search(r"ID: ([a-f0-9]+)", line)
            if match:
                run_id = match.group(1)

        current_run_lines.append(line)

    # Save the last run
    if current_run_lines:
        save_run(current_run_lines, run_timestamp, run_id, run_count)
        run_count += 1

    print(f"Successfully split logs into {run_count} individual files in '{OUTPUT_DIR}'.")

def save_run(lines, timestamp, run_id, count):
    # Determine filename
    # Priority: Timestamp -> RunID -> Count
    if timestamp != "unknown":
        details = timestamp
    elif run_id != "unknown":
        details = f"run_id_{run_id}"
    else:
        details = f"run_{count}"
    
    filename = f"run_{details}.log"
    # Ensure unique filename if timestamp collision (fast runs)
    if os.path.exists(os.path.join(OUTPUT_DIR, filename)):
        filename = f"run_{details}_{count}.log"

    filepath = os.path.join(OUTPUT_DIR, filename)
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Saved: {filename} ({len(lines)} lines)")

if __name__ == "__main__":
    split_logs()
