# Flappy Bird with Real-Time Hand Tracking

Play Flappy Bird using your hand or arm as a controller!
This project uses **Python**, **OpenCV**, **MediaPipe**, and **Pygame** to let you control the bird with real-time hand or arm movements via your webcam.

## Features
- Hands-free gameplay using webcam
- Real-time hand/arm tracking
- Classic Flappy Bird mechanics
- High score tracking

## How It Works
1. Start the game.
2. Raise or move your hand/arm to make the bird flap.
3. Avoid the pipes and try to beat your high score!

## Requirements
- Python 3.7+
- OpenCV
- MediaPipe
- Pygame

Install dependencies with:
```bash
pip install -r requirements.txt
```

## Usage
```bash
python main.py
```
Make sure your webcam is connected and accessible.

## Project Structure
- **main.py** - Main game logic
- **luludetector.py** - Hand/arm motion detection
- **sprites/** - Game assets (images, sounds)
- **high_score.txt** - High score storage
- **requirements.txt** - Python dependencies

## Credits
- Inspired by the original Flappy Bird
- Hand tracking powered by [MediaPipe](https://google.github.io/mediapipe/)

## License
MIT License
