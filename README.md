# AI Smart Home Guardian – Face Recognition Web App
## Setup on Windows

### 1. Install Prerequisites

```
# Install Python 3.10+ from python.org
# Install CMake (required for dlib):
winget install Kitware.CMake

# Install Visual Studio Build Tools (for dlib compilation):
# Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
# Select "Desktop development with C++" workload
```

### 2. Install Python Dependencies

```cmd
cd face_guardian
pip install -r requirements.txt
```

> ⚠️ `face-recognition` installs `dlib` which needs CMake + Visual C++ Build Tools.
> If you hit errors, try: `pip install dlib` first, then `pip install face-recognition`

### 3. Add Your Known Faces to the Dataset

Place face images in the `dataset/` folder:

**Option A – Flat folder (simple):**
```
dataset/
  john.jpg
  mary.png
  ravi.jpg
```

**Option B – Subfolders (multiple photos per person = better accuracy):**
```
dataset/
  john/
    photo1.jpg
    photo2.jpg
  mary/
    selfie.png
    id_photo.jpg
```

> 💡 Tips for best results:
> - Use clear, front-facing photos
> - Good lighting
> - At least 1 photo per person (3+ is better)
> - Supported: JPG, PNG, BMP, WEBP

### 4. Run the Server

```cmd
python manage.py runserver
```

Then open your browser: **http://127.0.0.1:8000**

---

## How It Works

1. Dataset images are loaded on startup and converted to 128-point face embeddings
2. You upload an image via the web UI
3. The system extracts the face embedding from your uploaded image
4. It compares against all dataset embeddings using cosine distance
5. If similarity > threshold → **SAFE ✅** (shows matched person's name)
6. If no match → **ALERT 🚨** (unknown person)

## Folder Structure

```
face_guardian/
├── manage.py
├── requirements.txt
├── dataset/              ← Put known face images HERE
├── media/uploads/        ← Temporary uploaded images (auto-created)
├── face_guardian/        ← Django project settings
│   ├── settings.py
│   └── urls.py
└── face_app/             ← Main application
    ├── recognition.py    ← Core face recognition logic
    ├── views.py          ← Django views
    ├── urls.py           ← URL routing
    └── templates/
        └── face_app/
            └── index.html ← Web UI
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `dlib` install fails | Install CMake + VS Build Tools (see Step 1) |
| `No face detected` | Use a clear front-facing photo with good lighting |
| False alerts for known person | Add more photos of that person to the dataset |
| Server not found | Make sure you ran `python manage.py runserver` |
