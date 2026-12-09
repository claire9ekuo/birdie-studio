
import serial
import csv
import time
import threading
import math
import statistics
from pathlib import Path

# ==============================
# SETTINGS
# ==============================

PORT = '/dev/cu.usbmodem2101'
BAUD = 115200

RECORD_SECONDS = 20
MAX_WAIT_SECONDS = 30
GAP_THRESHOLD_MS = 100

ROOT = Path(__file__).resolve().parent / 'trials'
ROOT.mkdir(exist_ok=True)

# ==============================
# CREATE NEXT TRIAL FOLDER
# ==============================

n = 1

while (ROOT / f'putt_{n:03d}').exists():
    n += 1

trial = ROOT / f'putt_{n:03d}'

# ==============================
# HELPER FUNCTIONS
# ==============================

def read_sample(arduino):
    line = arduino.readline().decode(
        'utf-8', errors='ignore'
    ).strip()

    parts = line.split(',')

    if len(parts) != 7:
        return None

    try:
        values = [float(v) for v in parts]

        if not all(math.isfinite(v) for v in values):
            return None

        return values

    except ValueError:
        return None


start_event = threading.Event()
cancel_event = threading.Event()


def wait_for_enter():
    try:
        input(
            '\nStart phone recording, '
            'then press Enter here: '
        )
        start_event.set()

    except EOFError:
        cancel_event.set()


# ==============================
# CONNECT TO ARDUINO
# ==============================

print('Connecting to Arduino...')

with serial.Serial(PORT, BAUD, timeout=0.2) as arduino:

    time.sleep(2)
    arduino.reset_input_buffer()

    print('Arduino connected.')
    print('Waiting for phone recording...')
    print('Incoming IMU data will be discarded.')

    input_thread = threading.Thread(
        target=wait_for_enter,
        daemon=True
    )

    input_thread.start()

    # Keep reading and discarding old data
    # while waiting for Enter.

    while not start_event.is_set():
        if cancel_event.is_set():
            raise SystemExit('Recording cancelled.')

        read_sample(arduino)

    arduino.reset_input_buffer()

    # ==============================
    # START RECORDING
    # ==============================

    trial.mkdir()

    samples = []
    first_timestamp = None
    last_timestamp = None
    invalid_timestamps = 0

    computer_start = time.monotonic()
    last_printed_second = -1

    print(f'\nRecording {trial.name}')
    print(f'Target duration: {RECORD_SECONDS} seconds')
    print('Make sync gesture, pause, then putt.')
    print('RECORDING STARTED!\n')

    try:
        while True:

            computer_elapsed = (
                time.monotonic() - computer_start
            )

            if computer_elapsed > MAX_WAIT_SECONDS:
                print('\nWARNING: Computer timeout.')
                break

            sample = read_sample(arduino)

            if sample is None:
                continue

            timestamp = sample[0]

            if first_timestamp is None:
                first_timestamp = timestamp

            if last_timestamp is not None:
                if timestamp <= last_timestamp:
                    invalid_timestamps += 1
                    continue

            last_timestamp = timestamp

            elapsed_ms = timestamp - first_timestamp
            elapsed_s = elapsed_ms / 1000

            # Reset timestamp to trial-relative time
            sample[0] = elapsed_ms

            samples.append(sample)

            current_second = int(elapsed_s)

            if current_second != last_printed_second:
                print(
                    f'{elapsed_s:.1f} / '
                    f'{RECORD_SECONDS} s',
                    flush=True
                )
                last_printed_second = current_second

            if elapsed_s >= RECORD_SECONDS:
                break

    except KeyboardInterrupt:
        print('\nRecording stopped manually.')

    computer_duration = (
        time.monotonic() - computer_start
    )

# ==============================
# SAVE CSV
# ==============================

if len(samples) < 2:
    raise SystemExit('ERROR: Insufficient IMU data.')

output_file = trial / 'imu.csv'

with output_file.open('w', newline='') as f:

    writer = csv.writer(f)

    writer.writerow([
        'time_ms',
        'ax', 'ay', 'az',
        'gx', 'gy', 'gz'
    ])

    writer.writerows(samples)

# ==============================
# RECORDING QUALITY CHECK
# ==============================

timestamps = [row[0] for row in samples]

duration_s = (
    timestamps[-1] - timestamps[0]
) / 1000

intervals = [
    timestamps[i] - timestamps[i - 1]
    for i in range(1, len(timestamps))
]

average_hz = (
    (len(samples) - 1) / duration_s
)

median_interval = statistics.median(intervals)

max_gap = max(intervals)

large_gaps = sum(
    gap > GAP_THRESHOLD_MS
    for gap in intervals
)

warnings = []

if abs(duration_s - RECORD_SECONDS) > 0.5:
    warnings.append('Unexpected IMU duration')

if abs(computer_duration - duration_s) > 1.0:
    warnings.append('Computer and IMU clocks disagree')

if large_gaps > 0:
    warnings.append('Large timestamp gaps detected')

if invalid_timestamps > 0:
    warnings.append('Non-increasing timestamps detected')

# ==============================
# PRINT SUMMARY
# ==============================

print('\n' + '=' * 45)
print('IMU RECORDING SUMMARY')
print('=' * 45)

print(f'Trial: {trial.name}')
print(f'IMU duration: {duration_s:.3f} s')
print(f'Computer duration: {computer_duration:.3f} s')
print(f'Samples: {len(samples)}')
print(f'Average sampling rate: {average_hz:.2f} Hz')
print(f'Median interval: {median_interval:.2f} ms')
print(f'Largest timestamp gap: {max_gap:.2f} ms')
print(f'Large gaps: {large_gaps}')
print(f'Invalid timestamps: {invalid_timestamps}')

if warnings:
    print('\nQUALITY CHECK: WARNING')

    for warning in warnings:
        print(f'- {warning}')

else:
    print('\nQUALITY CHECK: PASS')

print(f'\nSaved: {output_file}')
print('Stop phone recording.')
print('Copy original video into this trial folder.')
print('Rename the video to video.mov.')
print('=' * 45)

