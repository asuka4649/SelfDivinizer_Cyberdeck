# Self-Divinizer Cyberdeck

**A Digital Twin of the Transcendent Self**  
*A ritual of becoming through human–AI interaction.*

Self-Divinizer is an interactive AI-powered cyberdeck inspired by self-divinization in Esoteric Buddhism, theosis in Eastern Orthodox Christianity, and Dr. Pat Pataranutaporn's research on AI digital twins and human flourishing. Drawing on the Shingon Buddhist concept of *Nyūga Ganyū* (入我我入), the project explores a symbolic digital twin that represents qualities a person might aspire to embody rather than a literal replica of their identity. These religious traditions are distinct conceptual inspirations, not equivalent doctrines.

Participants enter their birth information, discover their guardian Buddhist deity, and capture a facial image. A generative AI pipeline combines their facial identity with the assigned deity image. They may accept or retake the resulting portrait, save it to a computer, print it, or end the ritual without an additional export.

The project combines physical computing, generative AI, interaction design, and digital fabrication to investigate AI-mediated self-perception and identity transformation. Psychological benefits are research questions, not established outcomes of the prototype.

**Current prototype:** v2.3 · Raspberry Pi interface + Windows GPU inference.

## Technical specifications

- **Hardware:** Raspberry Pi 5 (8 GB), Waveshare 3.4-inch circular DSI LCD (800 × 800), Raspberry Pi Camera Module 3 with autofocus, 5-way directional controller, ELEGOO Dupont jumper wires, manual soldering, GPIO wiring, and external momentary power switch.
- **Software:** Python, Pygame, OpenCV, NumPy, Picamera2, libcamera, GPIO Zero, CUPS, and Avahi.
- **Generative AI:** ComfyUI, PyTorch, NVIDIA CUDA, GPU-accelerated face transformation (prototype GPU: NVIDIA GeForce RTX 4060 Laptop GPU).
- **3D design & fabrication:** GPT-6.2-assisted design ideation, Blender, custom enclosure modeling, ELEGOO Neptune 3 Pro, filament-based FDM printing, and iterative prototyping.
- **System architecture:** Distributed edge–GPU computing, HTTP API communication over an encrypted SSH reverse tunnel.
- **Research areas:** Human–AI interaction, digital twins, cyborg psychology, computational spirituality, self-perception, and human flourishing.

## Software workflow

```mermaid
flowchart TD
    A[Start ritual] --> B[Birth information]
    B --> C[Guardian deity assignment]
    C --> D[Live camera preview]
    D --> E[Captured portrait review]
    E -->|Retake| D
    E -->|Use this portrait| F[Image preprocessing and upload]
    F --> G[ComfyUI GPU face transformation]
    G --> H[Your Divinized Self]
    H -->|Retake| D
    H -->|Use this image| I[Image Complete]
    I --> J[Save to computer]
    I --> K[Discover printer and confirm print]
    I --> L[No thanks / Back to Beginning]
    J -->|Back to export menu| I
    K -->|Back to export menu| I
    J -->|Back to Beginning| M[Session reset]
    K -->|Back to Beginning| M
    L --> M
    M --> A
```

## System architecture

```text
Raspberry Pi 5                               Windows GPU computer
--------------                               --------------------
Circular LCD / GPIO / Camera                 ComfyUI + PyTorch + CUDA
Python / Pygame / OpenCV                     127.0.0.1:8188
ComfyUI client :18188  <--- SSH tunnel --->  AI inference API
Export client  :18765  ---- SSH tunnel --->  export_receiver.py :18765
CUPS --> local/network printer              exports/*.png
```

ComfyUI and the export receiver remain on the Windows loopback interface. The SSH reverse forwards expose them on the Pi's loopback interface without requiring inbound firewall rules for these services. The Pi needs a reachable Windows computer running the tunnel for AI transformation.

## Project files

Place the following runtime files together. This is the expected layout, not a claim that every asset is distributed in the repository.

```text
self-divinizer/
├── deck_pi_v23.py       # Current Raspberry Pi ritual application
├── deck_pi.py           # Shared Pi camera, display and preflight helpers
├── deck.py              # Guardian mapping and image/print helpers; laptop prototype
├── comfy.py             # ComfyUI HTTP API bridge
├── transform.py         # Optional geometry-based portrait transformation
├── export_receiver.py   # Windows-only PNG export service
├── workflow_api.json    # ComfyUI workflow exported in API format
└── deities/
    ├── amida.jpg
    ├── dainichi.jpg
    ├── fudo_myoo.jpg
    ├── fugen.jpg
    ├── kokuzo.jpg
    ├── monju.jpg
    ├── seishi.jpg
    ├── senju_kannon.jpg
    └── landmarks.json   # Optional; needed for geometry fallback
```

Additional development tools, if included: `comfy_test.py` (laptop webcam/API test), `annotate.py` (deity landmarks), `recrop.py` (deity crop adjustment), `preview.py` (geometry preview), and `self_divinizer_blender.py` (enclosure modeling script for Blender). Earlier `deck_pi_v2*.py` versions are not needed to run v2.3, except for the shared `deck_pi.py` listed above.

## Installation — first-time setup

### 1. Prepare the hardware and Raspberry Pi OS

Install 64-bit Raspberry Pi OS **with a desktop environment** on the microSD card. Configure the DSI display and CSI camera using the instructions for your particular hardware. Enable SSH (via Raspberry Pi Imager or `sudo raspi-config`) and connect the Pi and Windows computer to a trusted network.

The current application requires only three controller inputs. Wire a compatible passive momentary switch to the following pins, with the Pi powered off during assembly:

| Controller | BCM GPIO | Physical header pin |
|---|---:|---:|
| UP | 17 | 11 |
| DOWN | 27 | 13 |
| CENTER | 24 | 18 |
| Common ground | — | 14 |

The software uses internal pull-up resistors and active-low button inputs. Verify the switch pinout before soldering. LEFT and RIGHT are not required by v2.3.

On the Pi, verify camera operation with `rpicam-hello --list-cameras`.

### 2. Connect from Windows and install Pi dependencies

Open Windows PowerShell. In the examples below, replace `piuser` and `192.168.1.100` with your Pi username and IP address. Replace `$HOME\self-divinizer` with the actual repository location if different.

**Windows PowerShell:**

```powershell
ssh piuser@192.168.1.100
```

Enter your Pi password (if using password authentication). The prompt changes from `PS C:\...>` to `piuser@raspberrypi:~ $`. You are now executing commands on the Pi.

**Raspberry Pi terminal (SSH):**

```bash
sudo apt update
sudo apt install -y python3-opencv python3-numpy python3-requests python3-pygame python3-gpiozero python3-lgpio python3-picamera2
mkdir -p ~/self_divinizer
python3 -c "import cv2, numpy, requests, pygame, gpiozero, picamera2; print('All libraries OK')"
```

System packages are recommended for Raspberry Pi OS to maintain compatibility with its camera and GPIO libraries. InsightFace is not required on the Pi for the default ComfyUI path.

Optional printer support:

```bash
sudo apt install -y cups cups-client avahi-daemon
sudo systemctl enable --now cups avahi-daemon
lpstat -e
```

Return to Windows PowerShell:

```bash
exit
```

### 3. Prepare ComfyUI on Windows

Install and launch [ComfyUI](https://www.comfy.org/) with a working GPU backend. The face-swap workflow must work independently before running the cyberdeck. Install the custom nodes (for example, ReActor) and compatible model files required by your workflow. The exact node versions and model weights depend on that workflow.

In the ComfyUI editor:

1. Prepare a face-swapping workflow with two Load Image nodes.
2. Set the node titles (not filenames) to `FACE` and `DEITY`, respectively.
3. Ensure the workflow produces the desired portrait as an image output. Prefer one output image because the current client retrieves the first image in the job history.
4. Export in **API format** as `workflow_api.json`, not the ordinary editor workflow JSON. Enable the relevant developer/API export option if necessary.
5. Place `workflow_api.json` in the project folder and copy all eight deity images into ComfyUI's input folder. Use images and model weights you are authorized to use and distribute.

For the Comfy Desktop layout used by this prototype, the following commands copy the assets and check the API. Adjust the input directory for your installation.

**Windows PowerShell:**

```powershell
cd "$HOME\self-divinizer"
Copy-Item .\deities\*.jpg "$env:LOCALAPPDATA\Comfy-Desktop\ComfyUI-Shared\input\"
Invoke-RestMethod http://127.0.0.1:8188/system_stats
```

A successful response contains system information. Leave ComfyUI running. The instructions assume its HTTP port is 8188; change the Windows destination port in the SSH command if necessary. The API workflow and deity images must be supplied separately if they are not bundled in the repository.

### 4. Transfer the application to the Pi

**Windows PowerShell:**

```powershell
cd "$HOME\self-divinizer"
scp deck_pi_v23.py deck_pi.py deck.py comfy.py transform.py workflow_api.json piuser@192.168.1.100:~/self_divinizer/
scp -r deities piuser@192.168.1.100:~/self_divinizer/
```

Keep `export_receiver.py` on Windows. You do not need to copy it to the Pi.

### 5. Test the controller

**Windows PowerShell:**

```powershell
ssh piuser@192.168.1.100
```

**Raspberry Pi terminal:**

```bash
cd ~/self_divinizer
python3 deck_pi_v23.py --test-buttons
```

Press and release UP, DOWN and CENTER separately; verify the raw and accepted events match the physical buttons. Press Ctrl+C to end the diagnostic, then `exit` to return to Windows.

## Running the application — every session

### Step 1 — Start ComfyUI on Windows

Launch ComfyUI Desktop or your configured ComfyUI server. Verify it in Windows PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8188/system_stats
```

### Step 2 — Start the Windows export receiver

Open a **new Windows PowerShell window** and run:

```powershell
cd "$HOME\self-divinizer"
python export_receiver.py
```

The receiver requires only Python's standard library. If `python` is unavailable, use `py -3 export_receiver.py` with a working Python launcher, or the Comfy Desktop Python interpreter (prototype installation):

```powershell
$comfy = "$env:LOCALAPPDATA\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI"
& "$comfy\.venv\Scripts\python.exe" export_receiver.py
```

Use **one** of these alternatives, not all three. Expected output includes `http://127.0.0.1:18765` and the `exports` folder path. Keep the receiver window open. This service is optional if digital export is not needed.

### Step 3 — Open the Raspberry Pi terminal with both SSH forwards

Open another **new Windows PowerShell window**. Stop any previous tunnel using these same ports before opening a new one.

```powershell
ssh -o ExitOnForwardFailure=yes -R 127.0.0.1:18188:127.0.0.1:8188 -R 127.0.0.1:18765:127.0.0.1:18765 piuser@192.168.1.100
```

Enter your password if prompted. The prompt now belongs to the **Raspberry Pi**. Keep this SSH session open throughout the ritual.

### Step 4 — Validate and launch the ritual interface

**Raspberry Pi terminal:**

```bash
cd ~/self_divinizer
python3 deck_pi_v23.py --check
```

Look for `Preflight PASSED` and, if the export receiver is active, `OK Windows export receiver`. Then run:

```bash
python3 deck_pi_v23.py
```

The circular display should show the Self-Divinizer main menu. No additional terminal commands are needed during the ritual.

### Step 5 — Operate the cyberdeck

| Input | Function |
|---|---|
| UP / DOWN | Move through menu items or adjust an editable value |
| CENTER | Open a field, confirm a value, or select a menu item |
| LEFT / RIGHT | Not required |

Select **Start ritual**. Highlight the year or month, press CENTER, adjust with UP/DOWN, then press CENTER to finish editing. January births use the preceding zodiac year; February births prompt for the fixed February 4 boundary used by this prototype (an approximation of Risshun).

Confirm the guardian deity, capture the portrait, and approve it for transformation. On **Your Divinized Self**, explicitly select **Use this image** or **Retake**. Retake returns to the camera with the same guardian deity. There is no automatic progression to the export page.

On **Image Complete**:

| Option | Behavior |
|---|---|
| Save to computer | Saves a full-resolution PNG returned by ComfyUI into the Windows `exports/` folder. |
| Print out | Discovers CUPS destinations, lets the participant select a printer and confirm, then submits a monochrome 384-dot dithered portrait. |
| No thanks | Ends the ritual without an additional export. |
| Back to Beginning | Clears the application's session image buffers and returns to the main menu. |

After saving or submitting a print job, return to the export menu or the beginning. Physical printing requires a compatible printer and working CUPS setup; a submitted job is not proof of a completed print. Unpaired Bluetooth printers are not discovered natively by this version.

### Step 6 — Access exported portraits and exit

Open a separate **Windows PowerShell** window:

```powershell
explorer "$HOME\self-divinizer\exports"
```

To stop the cyberdeck, choose **Exit application** and confirm, or press Ctrl+C in the application SSH terminal. Type `exit` to close that tunnel. Stop the export receiver with Ctrl+C in its own window when no longer needed.

## Troubleshooting

| Symptom | Check / solution |
|---|---|
| `Connection refused` at Pi port 18188 | Start ComfyUI on Windows, check `/system_stats`, and establish the dual-port SSH tunnel in Step 3. |
| `remote port forwarding failed for listen port 18188` | Close the older forwarding SSH session; on the Pi, use `sudo ss -ltnp 'sport = :18188'` to inspect the listener. |
| Missing `workflow_api.json` or deity file | Check the project layout and exact filenames; use API-format JSON with the required node titles. |
| `python3: can't open file` | Transfer the current script from Windows using SCP and enter `~/self_divinizer` on the Pi. |
| Windows path fails in Bash or Python is not found on Windows | Check the terminal prompt. Transfer files from Windows; run the Pi GUI and GPIO tests only after SSH login. |
| Controller selects the wrong item | Stop the GUI and run `python3 deck_pi_v23.py --test-buttons`; verify wiring and solder joints against the pin table. |
| Export receiver unavailable | Verify the receiver on Windows at port 18765 and the second SSH forward. |
| Printer not detected | Check `python3 deck_pi_v23.py --list-printers`, CUPS service status, printer setup and local network discovery. |

## Privacy and prototype limitations

The participant's captured face is transferred to ComfyUI through the SSH tunnel. ComfyUI may retain `deck_capture.png` in its input folder and generated images in its output or temporary folders. Selecting **No thanks** or **Back to Beginning** clears application buffers but does **not** delete these server-side files or guarantee secure erasure. Printing can also create spool files. Obtain informed consent, restrict access to the machine, and establish an appropriate retention/deletion policy before collecting participant data. Keep exported portraits, captures, personal data, credentials, and unlicensed assets out of the public repository.

The interface and distributed pipeline are prototype software. Printer compatibility, enclosure fit, and deployment on other hardware require validation. The optional geometry fallback (`--geometry-fallback`) additionally requires compatible InsightFace/ONNX Runtime dependencies and deity landmarks; it is not part of the default setup.
