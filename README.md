# Wearable Motion Sensor for Sports and Activity Recognition

**Bachelor thesis, German University in Cairo (2024)**: *Machine Learning Based Analysis of Sports Movement*

A battery-powered wearable that records 6-axis motion data (accelerometer + gyroscope), stores it on an SD card or streams it over Wi-Fi, and feeds a machine-learning pipeline that recognises human activities. I designed and built the full system: hardware integration, custom PCB, firmware, data collection, and ML analysis. The decision-tree classifier reached **95.79% average accuracy** across five activities (sitting, standing, walking, upstairs, downstairs), and the device was also used to record and visualise tennis strokes (forehand, backhand, serve).

<p align="center">
  <img src="docs/images/device-assembled.jpg" alt="Assembled wearable device on its custom PCB" width="480">
</p>

## System overview

```mermaid
flowchart LR
    subgraph W["Wearable device (custom PCB)"]
        BAT["LiPo battery"] --> CHG["TP4056 charger"]
        CHG -->|"power"| ESP["ESP32-CAM"]
        IMU["MPU6050<br/>accel + gyro"] -->|"I2C"| ESP
        TOUCH["TTP223 touch sensor<br/>start / stop / reset"] -->|"GPIO12"| ESP
    end
    ESP -->|"Offline mode"| SD[("SD card<br/>data.csv")]
    ESP -->|"Online mode<br/>Wi-Fi / TCP :12345"| RX["Python TCP receiver"]
    SD --> DS[("Labelled CSV dataset")]
    RX --> DS
    DS --> ML["Python analysis<br/>smoothing, features,<br/>decision tree"]
    ML --> OUT["Activity recognition<br/>+ tennis stroke plots"]
```

| Block | What it does |
| --- | --- |
| **Sensing** | MPU6050 IMU reads 3-axis acceleration and 3-axis angular rate over I2C. |
| **Control** | ESP32-CAM runs the firmware; a TTP223 touch sensor lets the wearer start, stop, and reset a recording without a computer. |
| **Power** | Single LiPo cell charged through a TP4056 module, powering the ESP32-CAM, IMU, and touch sensor from one supply and common ground. |
| **Data path** | Two recording modes: **offline** (CSV written to the on-board SD card) and **online** (samples streamed over Wi-Fi/TCP to a Python receiver that writes CSV). |
| **Analysis** | Python scripts smooth the signals (20-sample moving average), extract per-trial statistical features, and train/evaluate a decision tree, with PCA, feature-importance, and confusion-matrix plots. |

### Hardware

| Wiring diagram | PCB schematic |
| --- | --- |
| ![Wiring diagram](docs/images/wiring-diagram.jpg) | ![Schematic](docs/images/schematic.jpg) |

| PCB layout (Fusion 360) | Manufactured PCB |
| --- | --- |
| ![PCB layout](docs/images/pcb-layout.jpg) | ![Manufactured PCB](docs/images/pcb-manufactured.jpg) |

## My role: what I designed and developed

This was my individual bachelor thesis, supervised by Prof. Dr. Mohamed Ehsan Ashour.

- **System design:** chose the components (ESP32-CAM, MPU6050, TTP223, TP4056 + LiPo) and defined the wiring, power, and the two recording modes.
- **PCB design:** designed the schematic, component placement, and routing in Autodesk Fusion 360, then assembled and soldered the manufactured board.
- **Firmware (Arduino C++):** wrote both sketches: touch-controlled SD-card logging and Wi-Fi/TCP streaming.
- **Software (Python):** wrote the TCP receiver that saves streamed samples to CSV, and the visualisation and analysis scripts.
- **Data collection:** recorded the human-activity and tennis-stroke datasets in this repository.
- **Machine learning:** feature extraction, standardisation, decision-tree training, and evaluation across five randomised iterations.

## What is implemented

- Touch-controlled recording of timestamps and six motion channels.
- Offline CSV logging to an SD card, or TCP transmission to a Python CSV receiver.
- Raw signal plots and smoothing with a 20-sample moving average.
- Trial-level statistical feature extraction, standardization, and decision-tree classification across five randomized iterations.
- PCA plots, feature importance plots, activity accuracy charts, a confusion matrix, and a decision-tree plot.

## Repository structure

| Path | Contents |
| --- | --- |
| [5205930 SUBMITTED.pdf](5205930%20SUBMITTED.pdf) | Submitted thesis: hardware connections, PCB development, methods, figures, and results. |
| [datacollectingcodes/offlinemode/](datacollectingcodes/offlinemode/) | Arduino sketch that writes `/data.csv` to the SD card. |
| [datacollectingcodes/onlinemode/](datacollectingcodes/onlinemode/) | Wi-Fi sketch and `wifiesp32cam.py` TCP receiver. |
| [datasetcollected/](datasetcollected/) | Recorded CSV files for human activities and tennis strokes. |
| [datavisualization.py](codes%20for%20data%20visualization%20and%20anaylsis/datavisualization.py) | Raw and smoothed accelerometer/gyroscope plots. |
| [docs/images/](docs/images/) | Wiring diagram, schematic, PCB layout, and photos of the board and assembled device (taken from the thesis). |
| [treeswithdws.py](codes%20for%20data%20visualization%20and%20anaylsis/treeswithdws.py) | Five-activity decision-tree analysis and evaluation plots. |

The CSV columns are `Time`, `Accel X`, `Accel Y`, `Accel Z`, `Gyro X`, `Gyro Y`, and `Gyro Z`. File prefixes mean sitting (`sit`), standing (`std`), walking (`wlk`), upstairs (`ups`), and downstairs (`dws`). Tennis recordings are `backhand.csv`, `forehand2.csv`, and `serve2.csv`.

## Run the analysis

Requirements: Python with pandas, NumPy, Matplotlib, seaborn, and scikit-learn. There is no dependency lockfile or specified Python version.

From the repository root:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn
cd datasetcollected
python "../codes for data visualization and anaylsis/datavisualization.py"
python "../codes for data visualization and anaylsis/treeswithdws.py"
```

Run from `datasetcollected` because the scripts open CSV filenames relative to the working directory. Plots open interactively; the scripts do not save figure files. Classification prints per-iteration, per-activity, and overall trial-level accuracy. Random sampling has no fixed seed, so a new run can differ from the thesis results.

## Collect new data

Use Arduino IDE with ESP32 board support and an `MPU6050.h` library compatible with `initialize()` and `getMotion6()`. The sketches also use the ESP32 Wire, WiFi, and SD_MMC libraries. Hardware includes an ESP32-CAM, MPU6050, and touch sensor; offline recording requires an SD card.

The actual sketch definitions use SDA GPIO **16**, SCL GPIO **13**, and touch GPIO **12**. Some comments and thesis wiring text refer to SDA GPIO 14, so reconcile the wiring with the sketch before uploading. Open the chosen `.ino` sketch in Arduino IDE; the online sketch may need a matching sketch-folder name when opened.

For Wi-Fi recording, configure network credentials and the receiving computer's IP address in `onlinemodeesp32cam.ino`. In `wifiesp32cam.py`, change `CSV_FILE_PATH` from its original Windows desktop path to a writable destination. Start the receiver from the repository root:

```bash
python datacollectingcodes/onlinemode/wifiesp32cam.py
```

The receiver listens on port **12345**, matching the sketch. Use the touch sensor to start recording, stop recording, and reset the device. Offline and online sketches have loop delays of 10 ms and 50 ms respectively. The recorded offline datasets show a median interval of 12 ms between samples, which is about 83 Hz. The receiver writes different column names from the offline CSVs, so align its headers with the analysis scripts before analyzing a new online recording.

## Results

The [thesis](5205930%20SUBMITTED.pdf) reports an average overall activity-recognition accuracy of **95.79%** across five trials in Table 4.1. It also contains tennis and human-activity signal plots, PCA visualizations, and a confusion matrix. This is a reported experimental result, not a guarantee for a new run or new recordings.

## Tech stack

Arduino C++, ESP32-CAM, MPU6050, TTP223, TP4056 + LiPo, Autodesk Fusion 360 (PCB), SD_MMC, Wi-Fi/TCP, Python, pandas, NumPy, scikit-learn, Matplotlib, and seaborn.

## Author

Abdelrahman Darwish ([GitHub @darwish012](https://github.com/darwish012)). The thesis names Prof. Dr. Mohamed Ehsan Ashour as supervisor and was submitted at the German University in Cairo on 19 May 2024.
