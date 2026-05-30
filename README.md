# AI Virtual Whiteboard

A highly interactive, real-time digital canvas application powered by **Python**, **OpenCV**, and **MediaPipe Hand Tracking**. Users can draw, erase, select colors, and clear the screen in mid-air using intuitive hand gestures captured by their webcam.

---

## Features
- ✨ **Fluid & Smooth Drawing:** Line interpolation prevents dotted lines when drawing at high speeds.
- 🎨 **Premium Overlay Toolbar:** A glassmorphism-styled header containing quick selection cards for **Red**, **Green**, **Blue**, and **Yellow** brushes.
- 🧽 **Interactive Eraser Options:** 
  - Standard Eraser selected from the menu toolbar.
  - Quick **Fist Eraser** gesture to wipe out drawing regions on the fly.
- 🧹 **Immediate Canvas Reset:** Reset/clear the digital canvas instantly using a dedicated pinky-finger posture or confirm with a dwell countdown on the "Clear All" menu card.
- 🖼️ **Masked Compositing:** Hand drawings are blended fully opaque over the webcam stream so they remain rich and vivid.
- 📦 **Completely Modular Codebase:** Separated into `detector.py` (hand tracking and posture extraction) and `app.py` (UI loop and compositing).

---

## Hand Gesture Reference

| Gesture | Hand Posture | Action |
|:---:|---|---|
| **Drawing Mode** | ☝️ **Index finger extended** (others closed) | Draws lines at index tip coordinate using current color & brush size |
| **Selection / Hover Mode** | ✌️ **Index + Middle fingers extended** | Cursor mode. Move finger tip over toolbar boxes to select colors or eraser |
| **Fist Eraser** | ✊ **All fingers closed (Fist)** | Activates large circular eraser centered around fist knuckles |
| **Clear Whiteboard** | 🤙 **Pinky finger extended** (others closed) | Instantly wipes clean all drawings from the canvas |

---

## Installation & Setup

Follow these simple steps to install dependencies and run the whiteboard:

### 1. Clone or Open Project Folder
Open your terminal or command prompt inside the project folder:
```bash
cd "AI Virtual Whiteboard"
```

### 2. Install Required Packages
Install the required libraries (`opencv-python`, `mediapipe`, `numpy`) using pip:
```bash
pip install -r requirements.txt
```

### 3. Run the Application
Start the main whiteboard program:
```bash
python app.py
```

---

## Inside the Codebase
- **`detector.py`**: Encapsulates the `HandDetector` class. Configures MediaPipe parameters dynamically, runs hand landmark inference, translates normalized points into screen coordinates, and checks individual finger postures.
- **`app.py`**: Controls the OpenCV camera stream, coordinates canvas updates, interpolates coordinate states, renders the header menu bar, handles confirmation dwell timers, and blends layers.

---

## UI Guide
1. **Toolbar Actions:** Hover over colors in **Selection Mode** (index + middle fingers up) to activate them immediately.
2. **Clear Screen Confirmation:** Hover over the `CLEAR ALL` toolbar option. A red progress bar will charge up inside the card. Keep your hand inside the block for ~1.3 seconds to clear the screen, preventing accidental wipes!
3. **Closing Window:** Press **`q`** or **`ESC`** while focused on the whiteboard window to quit.
