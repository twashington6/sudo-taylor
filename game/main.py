import os
from pathlib import Path

# silence TensorFlow's chatty startup logs (must be set BEFORE importing tensorflow)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import pygame
from tensorflow import keras

# ── LOAD MODEL ONCE ──────────────────────────────────────────────────
# Path(__file__) is this file's location, so the path works no matter
# which folder this is launched from (no more cwd headaches).
MODEL_PATH = Path(__file__).resolve().parent.parent / "backend" / "data" / "final_model.keras"
model = keras.models.load_model(MODEL_PATH)

# ── PYGAME SETUP ─────────────────────────────────────────────────────
pygame.init()
screen = pygame.display.set_mode((600, 500))
pygame.display.set_caption("sudo-tay")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 32)
big_font = pygame.font.SysFont(None, 64)

# Rect(x, y, width, height) -- Pygame uses these for positions and clicks
BOX = pygame.Rect(160, 60, 280, 280)
SUBMIT_BTN = pygame.Rect(160, 370, 130, 45)
CLEAR_BTN = pygame.Rect(310, 370, 130, 45)

# The drawing lives on its own Surface (an off-screen image).
# Black background + white strokes, because that's exactly how
# collect_data.py made your training images.
canvas = pygame.Surface((280, 280))
canvas.fill((0, 0, 0))

BRUSH_RADIUS = 12  # same as the circle size in collect_data.py


def predict(surface):
    """Turn the canvas into the same shape the model was trained on."""
    raw = pygame.image.tobytes(surface, "RGB")                    # raw pixel bytes
    img = np.frombuffer(raw, dtype=np.uint8).reshape(280, 280, 3)
    img = img[:, :, 0]                                            # grayscale: keep one channel
    img = cv2.resize(img, (28, 28))                               # 280x280 -> 28x28
    img = img / 255.0                                             # normalize 0-1
    img = img.reshape(1, 28, 28, 1)                               # (batch, h, w, channels)
    probs = model.predict(img, verbose=0)[0]
    return int(np.argmax(probs)), float(np.max(probs))


def draw_stroke(start, end):
    """Connect two mouse positions so fast strokes don't leave gaps."""
    pygame.draw.line(canvas, (255, 255, 255), start, end, BRUSH_RADIUS * 2)
    pygame.draw.circle(canvas, (255, 255, 255), end, BRUSH_RADIUS)


def draw_button(rect, label, color):
    pygame.draw.rect(screen, color, rect, border_radius=8)
    text = font.render(label, True, (255, 255, 255))
    screen.blit(text, text.get_rect(center=rect.center))


drawing = False
last_pos = None
result_text = ""

# ── GAME LOOP ────────────────────────────────────────────────────────
# Every frame: 1) handle input  2) update state  3) draw everything
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if BOX.collidepoint(event.pos):
                drawing = True
                last_pos = (event.pos[0] - BOX.x, event.pos[1] - BOX.y)
                draw_stroke(last_pos, last_pos)
            elif CLEAR_BTN.collidepoint(event.pos):
                canvas.fill((0, 0, 0))
                result_text = ""
            elif SUBMIT_BTN.collidepoint(event.pos):
                digit, conf = predict(canvas)
                result_text = f"I see a {digit}  ({conf * 100:.0f}% sure)"

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            drawing = False
            last_pos = None

        elif event.type == pygame.MOUSEMOTION and drawing:
            # convert screen coords -> canvas coords
            pos = (event.pos[0] - BOX.x, event.pos[1] - BOX.y)
            draw_stroke(last_pos, pos)
            last_pos = pos

    # draw everything
    screen.fill((30, 30, 35))
    screen.blit(canvas, BOX.topleft)
    pygame.draw.rect(screen, (59, 130, 246), BOX, 3)  # border
    draw_button(SUBMIT_BTN, "Submit", (37, 99, 235))
    draw_button(CLEAR_BTN, "Clear", (75, 85, 99))
    screen.blit(font.render("Draw a number:", True, (220, 220, 220)), (160, 25))
    screen.blit(big_font.render(result_text, True, (74, 222, 128)), (80, 440))

    pygame.display.flip()
    clock.tick(60)  # cap at 60 frames per second

pygame.quit()