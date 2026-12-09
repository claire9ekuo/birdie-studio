# Birdie Studio

A low-cost putting training assistant developed for Sensing and Internet of Things coursework. It combines shaft-mounted Arduino Nano 33 BLE Rev2 inertial sensing with smartphone video to provide feedback for independent putting practice.

## System

Arduino IMU -> USB serial -> Python acquisition; smartphone video -> OpenCV ball tracking and motion extraction; temporal synchronisation -> stroke segmentation and feature extraction -> Streamlit dashboard.

The prototype runs locally. Video transfer and quality checks are manual; it is not a live wireless or cloud system.

## Installation

From the repository directory on macOS, using Python 3:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Launch the dashboard

```bash
python -m streamlit run birdie_app_verified.py
```

Use the verified application filename instead if it is the version supplied with the final submission. The dashboard reads `trials/all_putts_pipeline.csv`. The included initial copy contains the 32 retained coursework trials. Individual trial graphs and replay require the original trial folders.

## Record and process a new putt

Upload the original Arduino firmware using Arduino IDE and the appropriate board and IMU library. Close Serial Monitor. Check the serial port in `record_imu_v3.py` (original setting `/dev/cu.usbmodem2101`, 115200 baud). Keep the camera fixed and use the original calibration matrix only for the corresponding camera setup; recalibrate if moved. Record the IMU and smartphone video, including the synchronisation gesture. The pipeline expects `trials/putt_NNN/imu.csv` and `video.mov`, and `calibration_120x60.npy` in the repository root.

```bash
python record_imu_v3.py
python putting_pipeline.py --trial putt_001
```

Replace the trial ID with the actual recording ID. Follow the OpenCV prompts and inspect the synchronisation and tracking results. Processing rebuilds the dashboard CSV from available per-trial feature files; preserve the original coursework dataset separately.

## Reproduce the reported regression analysis

```bash
python predict_distance.py all_putts_final.csv
```

The script evaluates six models using leave-one-out cross-validation and writes results to `prediction_results/`. The final dataset contains 32 retained trials; putt_026 is excluded. The best model uses pre-impact peak angular velocity (MAE 13.32 cm, RMSE 17.51 cm, R² 0.617 against video distance). Camera distance MAE against physical measurements is 1.19 cm. The data come from one golfer under controlled conditions, limiting generalisability.

## Repository contents

- `birdie_app_final.py`: dashboard entry point (available version)
- `record_imu_v3.py`: serial acquisition
- `putting_pipeline.py`: video processing, synchronisation and stroke features
- `predict_distance.py`: regression evaluation
- `all_putts_final.csv`: fixed coursework dataset
- `trials/`: dashboard data and individual recordings when supplied
- `prediction_results/`: model evaluation outputs

## Demonstration

See the demonstration video linked in the coursework report cover page.
