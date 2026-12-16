This is a NPU assisted packet sniffer for the flipper one.
Detects basic intrusion attempts.
This was done with Gemini


Prep.
Install python3-venv and python3-nuympy and git
clone the repo

cd ~/flipper-npu-ids/device
python3 -m venv --system-site-packages venv
./venv/bin/pip install rknn-toolkit-lite2 onnxruntime

The start command depends on the interface being monitored (eth0, eth1 or wlan0

sudo ./venv/bin/python3 flipper_npu_sniffer.py -i eth0

Verify output
[*] Flipper One NPU Sniffer active on eth0 [RK3576_NPU]
[*] FlipCTL 256x144 UI serving on http://127.0.0.1:8765
Open the flipctl web app and go to http://127.0.0.1:8765
Its designed to output to the 256 x 144 front screen
