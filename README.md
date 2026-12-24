# sudo_tay
A desktop Sudoku game you play by **writing the numbers by hand using a stylus**. A CNN trained on my own handwriting (you will be able to upload your own in the future!) reads each digit and fills in the board. Typing will be supported too, so the game works without a stylus.

**Status:** early prototype. A drawing box and a Submit button work, and the model guesses the digit. The Sudoku board itself isn't built yet.
--
## What's been done so far

### 1. Base digit model (`backend/model.py`)
- Loads the MNIST dataset (70,000 handwritten digits).
- Normalizes pixels to 0-1 and reshapes to `(28, 28, 1)`.
- Trains a small CNN: 2x (Conv2D + MaxPooling) -> Flatten -> Dense(128) -> Dropout(0.5) -> Dense(10, softmax).
- Reaches about 99% on MNIST and saves `backend/data/mnist_model.keras`.

### 2. Personal handwriting dataset (`backend/collect_data.py`)
- OpenCV drawing window: draw a digit, press `S` to save, `R` to retry, `Q` for the next digit.
- Saves 28x28 white-on-black PNGs to `backend/data/my_handwriting/<digit>/`.
- Won't overwrite earlier samples; numbering continues from the highest existing file.
- Dataset is roughly 100 samples per digit.

### 3. Fine-tuning (`backend/train_on_data.py`)
- Loads the MNIST model and freezes the conv layers, so only the classifier head adapts to my handwriting.
- Uses data augmentation (small rotation, shift, zoom), class weights to balance uneven digit counts, and early stopping.
- Prints a confusion matrix, overall accuracy, and per-digit accuracy.
- Saves `backend/data/final_model.keras`.
- Current validation accuracy is about **85%**. The weakest digits are 1, 8 and 9.
- Unfreezing all layers made results worse, so the conv layers stay frozen.

### 4. API server (`backend/main.py`)
- FastAPI app with `/health` and `/predict` (upload an image, get back `{digit, confidence}`).
- Loads the model once at startup, so predictions are fast.
- Not used by the game right now, because the game loads the model directly. It's kept for a possible web or mobile client later.

### 5. Game prototype (`game/main.py`)
- Pygame window with a 280x280 drawing box, **Submit** and **Clear** buttons.
- Submit resizes the canvas to 28x28, runs the model, and shows the predicted digit with a confidence percentage.
- The canvas is white strokes on black with a 12 px brush. This matches how the training data was made, and preprocessing at prediction time must match training.

### Detours (decisions already made)
- Flutter/Dart for the desktop app was tried and dropped (for now). Pygame keeps everything in Python and needs no server.
- Possible future revisit: a prettier front end (Godot, Flutter, or web) once the game logic works.

---

## Project structure

```
sudo-taylor/
├── backend/
│   ├── data/
│   │   ├── handwriting/        # gitignored: my 0-9 handwriting PNGs
│   │   ├── mnist_model.keras   # gitignored: base model
│   │   └── final_model.keras   # gitignored: fine-tuned model (used by the game)
│   ├── collect_data.py         # draw + save handwriting samples
│   ├── model.py                # train base CNN on MNIST
│   ├── train_on_data.py        # fine-tune on my handwriting + evaluation
│   ├── main.py                 # FastAPI server (optional)
│   └── venv/                   # gitignored: Python environment
├── game/
│   ├── main.py                 # Pygame app
│   └── assets/                 # hand-drawn art goes here (planned)
├── requirements.txt
├── dev_notes.txt
└── README.md
```

---
## Setup on a new Windows PC

### 1. Install Python 3.12, **64-bit**
- Download the 3.12.x **Windows installer (64-bit)** from python.org and tick **"Add python.exe to PATH"**.
- Use 3.12 rather than the newest Python, because TensorFlow and pygame lag behind new releases.
- A 32-bit Python or a too-new version makes pip try to compile packages from source (you'll see `.tar.gz` downloads and C compiler errors). Prebuilt packages show `.whl`.

### 2. Clone the repo
Keep it **outside OneDrive** (for example `C:\dev\sudo-taylor`). The venv has thousands of files that OneDrive will try to sync.

```powershell
git clone https://github.com/twashington6/sudo-taylor.git
cd sudo-taylor
```

### 3. Create the virtual environment
```powershell
py -3.12-64 -m venv backend\venv
.\backend\venv\Scripts\python -c "import struct; print(struct.calcsize('P')*8)"   # should print 64
.\backend\venv\Scripts\python -m pip install -r requirements.txt
```
If `py -3.12-64` isn't recognized, use the full path to your 3.12 `python.exe` instead.

In VS Code, press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick `backend\venv\Scripts\python.exe`.

### 4. Get the trained model
Trained models and handwriting images are gitignored, so they don't come with a clone. Either:

- **Copy** `final_model.keras` from another computer into `backend/data/` (fastest), or
- **Retrain from scratch** (run everything from the repo root):
  ```powershell
  .\backend\venv\Scripts\python backend\model.py           # base model on MNIST
  .\backend\venv\Scripts\python backend\collect_data.py    # record ~100 samples per digit
  .\backend\venv\Scripts\python backend\train_on_data.py   # fine-tune + evaluation
  ```
  Paths in these scripts are relative to the repo root, so always launch them from there.

### 5. Run the game
```powershell
.\backend\venv\Scripts\python game\main.py
```
TensorFlow takes a few seconds to load before the window appears.

### Optional: run the API server
```powershell
cd backend
..\backend\venv\Scripts\python -m uvicorn main:app --reload
```
Then visit `http://localhost:8000/docs` to test `/predict`. Stop it with `Ctrl+C`.

### Troubleshooting
| Symptom | Likely cause |
|---|---|
| pip downloads `.tar.gz` and fails with compiler or meson errors | Wrong Python: not 3.12, or the 32-bit build |
| `...\venv\Scripts\python is not recognized` | The venv isn't created on this machine yet (step 3) |
| Model file not found | `final_model.keras` is gitignored; copy or retrain (step 4) |
| PowerShell won't run `activate` | Skip activation and call `.\backend\venv\Scripts\python` directly |
| `uvicorn: Could not import module "main"` | Run it from inside `backend/` |

---

## Roadmap

### Next up
- [ ] Replace the plain rectangle with hand-drawn assets (`pygame.image.load`)
- [ ] Draw a 9x9 Sudoku board with clickable cells
- [ ] Per-cell handwriting input: draw in a cell, run the model, fill in the digit
- [ ] Keyboard input as an alternative to handwriting
- [ ] Low-confidence handling: ask the player to confirm when confidence is under about 70%

### Game logic
- [ ] Port the puzzle generator to Python (backtracking solver, remove cells while keeping a unique solution)
- [ ] Difficulty levels based on number of clues
- [ ] Mistake highlighting and win detection
- [ ] Timer

### Model improvements
- [ ] Collect more samples for 1, 8 and 9
- [ ] Consider retraining on digits 1-9 only, since Sudoku has no 0
- [ ] Log real in-game drawings (with corrections) as new training data and retrain periodically
- [ ] Preprocessing that centers and scales the digit like MNIST does, so tiny or off-center writing still works

### Persistence and polish
- [ ] High score times (SQLite locally, hosted database later if online)
- [ ] Sound and animation
- [ ] Revisit a nicer front end with a game engine

### Shipping
- [ ] Convert the model to ONNX or TFLite so TensorFlow doesn't need to be bundled
- [ ] Package with PyInstaller into a single `.exe`
- [ ] Decide how to distribute the model (bundled, or downloaded on first run)
- [ ] Pin dependency versions and add basic tests

---

## Concepts practiced
Train/test split and validation, normalization, convolution and pooling, dropout and overfitting, transfer learning and fine-tuning, data augmentation, class imbalance, confusion matrices, matching preprocessing between training and inference, game loops, and Python virtual environments.

## Notes
- Python 3.12 (64-bit) is required.