# sudo_tay
A desktop Sudoku game you play by **writing the numbers by hand using a stylus**. A CNN trained on my own handwriting (you will be able to upload your own in the future!) reads each digit and fills in the board. Typing will be supported too (eventually), so the game works without a stylus, but beware that this kinda defeats the purpose of the project!!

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

### In-app model management and personalization
Goal: the app works on a fresh install and lets players personalize it from inside the game.

**Launch logic**
```
final_model.keras exists?
  yes -> load it; offer "Retrain / add more samples" in settings
  no  -> mnist_model.keras exists?
           yes -> load it; show a "Not personalized yet. Calibrate?" button
           no  -> train the base model (or, better, ship it with the app)
```
- [ ] Ship `mnist_model.keras` with the app (a few MB, the same for everyone, safe to commit), so a usable model always exists
- [ ] Check which models exist at launch and pick a mode as above
- [ ] "Calibrate" button that runs sample collection, then training
- [ ] If `final_model.keras` exists, offer "Add more samples / retrain" from the app

**Retraining rules**
- [ ] Always fine-tune from `mnist_model.keras` on the full dataset, never stack fine-tunes on `final_model.keras` (avoids drift and forgetting)
- [ ] Compare validation accuracy and only replace `final_model.keras` if the new model isn't worse
- [ ] Keep the previous model as `final_model.prev.keras` for rollback
- [ ] Save to a temp file and rename, so a crash can't corrupt the model
- [ ] Let the player choose whether new samples are added to `my_handwriting/`, and whether the model is updated

**Calibration experience**
- [ ] Short first calibration (about 10-15 samples per digit), then optional "improve accuracy" sessions
- [ ] Target the weak digits from the confusion matrix in those later sessions
- [ ] Sudoku only needs 1-9. Handle the missing `0` folder (`flow_from_directory` renumbers classes, so labels must be mapped back to the model's 10 outputs, or keep 10 classes and skip 0 samples)

**Engineering needed first**
- [ ] Refactor `collect_data.py` and `train_on_data.py` into importable functions (scripts do things, libraries offer things), each keeping an `if __name__ == "__main__":` entry point
- [ ] Split shared code into modules: `paths.py` (all file locations), `preprocess.py` (canvas to 28x28, used by both collecting and predicting), `training.py`, `dataset.py`
- [ ] Build the collection screen on the Pygame canvas instead of the OpenCV window, so the training and prediction formats can't drift apart
- [ ] Run training in a background thread so the window doesn't freeze, with a Keras callback feeding a progress bar ("Training... epoch 3/10")
- [ ] Train a copy of the model and swap it in when finished, so predictions never use a half-trained model
- [ ] Store user data (handwriting images, `final_model.keras`) in `%APPDATA%\SudoTaylor\`, and keep read-only files (`mnist_model.keras`, art) inside the app bundle, since an installed exe often can't write next to itself

**Later optimization**
- [ ] Since the conv layers are frozen, pass images through them once, cache the features, and train only the dense head (seconds instead of minutes, and possibly without full TensorFlow)

Thoughts on build order: (1) refactor scripts into functions plus `paths.py`, (2) launch-time model check and "not personalized" banner, (3) in-game collection screen, (4) threaded training with progress bar.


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
- [ ] Decide on exe size vs. in-app training: bundling TensorFlow (hundreds of MB) allows training inside the app; converting to ONNX or TFLite gives a small play-only app but can't train, so training would stay a separate tool
- [ ] Package with PyInstaller into a single `.exe`
- [ ] Bundle `mnist_model.keras`; keep `final_model.keras` and handwriting data in the user's `%APPDATA%` folder
- [ ] Pin dependency versions and add basic tests

---

## Concepts practiced
Train/test split and validation, normalization, convolution and pooling, dropout and overfitting, transfer learning and fine-tuning, data augmentation, class imbalance, confusion matrices, matching preprocessing between training and inference, game loops, and Python virtual environments.

## Notes
- Python 3.12 (64-bit) is required.