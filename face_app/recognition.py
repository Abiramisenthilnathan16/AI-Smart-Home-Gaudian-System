import os
import numpy as np
from PIL import Image, ExifTags
from django.conf import settings
from deepface import DeepFace


SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

# ── GLOBAL DATASET CACHE ──
# Loaded once at startup, not on every request
_dataset_cache = None
_dataset_mtime = None


def fix_image(image_path):
    """Open image, fix EXIF rotation, return RGB numpy array."""
    img = Image.open(image_path)
    try:
        for orientation in ExifTags.TAGS.keys():
            if ExifTags.TAGS[orientation] == 'Orientation':
                break
        exif = img._getexif()
        if exif and orientation in exif:
            if exif[orientation] == 3:   img = img.rotate(180, expand=True)
            elif exif[orientation] == 6: img = img.rotate(270, expand=True)
            elif exif[orientation] == 8: img = img.rotate(90, expand=True)
    except Exception:
        pass
    img = img.convert('RGB')
    # Resize large images for speed (max 800px wide)
    if img.width > 800:
        ratio = 800 / img.width
        img = img.resize((800, int(img.height * ratio)), Image.LANCZOS)
    return np.ascontiguousarray(np.array(img, dtype=np.uint8))


def get_dataset_mtime():
    """Get latest modification time of dataset folder."""
    dataset_path = settings.DATASET_PATH
    if not os.path.exists(dataset_path):
        return None
    mtimes = []
    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            if f.lower().endswith(SUPPORTED_EXTENSIONS):
                mtimes.append(os.path.getmtime(os.path.join(root, f)))
    return max(mtimes) if mtimes else None


def load_dataset_encodings(force_reload=False):
    """
    Load face embeddings from dataset — cached in memory.
    Auto-reloads if dataset files change.
    """
    global _dataset_cache, _dataset_mtime

    current_mtime = get_dataset_mtime()

    # Return cache if nothing changed
    if not force_reload and _dataset_cache is not None and _dataset_mtime == current_mtime:
        return _dataset_cache

    print("[INFO] Loading dataset into memory...")
    dataset_path = settings.DATASET_PATH
    known_faces = []

    if not os.path.exists(dataset_path):
        _dataset_cache = known_faces
        _dataset_mtime = current_mtime
        return known_faces

    for entry in os.scandir(dataset_path):
        if entry.is_dir():
            person_name = entry.name
            for file in os.scandir(entry.path):
                if file.is_file() and file.name.lower().endswith(SUPPORTED_EXTENSIONS):
                    emb = _get_embedding(file.path)
                    if emb is not None:
                        known_faces.append({'name': person_name, 'encoding': emb})
        elif entry.is_file() and entry.name.lower().endswith(SUPPORTED_EXTENSIONS):
            person_name = os.path.splitext(entry.name)[0]
            emb = _get_embedding(entry.path)
            if emb is not None:
                known_faces.append({'name': person_name, 'encoding': emb})

    _dataset_cache = known_faces
    _dataset_mtime = current_mtime
    print(f"[INFO] Dataset loaded: {len(known_faces)} embeddings for {len(set(f['name'] for f in known_faces))} persons")
    return known_faces


def _get_embedding(image_path):
    """Get DeepFace embedding for a single image."""
    try:
        result = DeepFace.represent(
            img_path=image_path,
            model_name='Facenet',
            enforce_detection=True,
            detector_backend='opencv'
        )
        return np.array(result[0]['embedding'])
    except Exception as e:
        print(f"[WARNING] Could not get embedding from {image_path}: {e}")
        return None


def cosine_similarity(a, b):
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def recognize_faces_in_frame(image_path, threshold=0.72):
    """
    Detect ALL faces in a frame and recognize each one.

    Returns:
    {
        'faces': [
            {
                'name': 'John' or 'Unknown',
                'status': 'safe' or 'alert',
                'confidence': 87.5,
                'box': {'x': 100, 'y': 80, 'w': 120, 'h': 140}  # pixel coords
            },
            ...
        ],
        'has_alert': True/False,
        'total_faces': 2,
        'dataset_count': 3,
        'error': None or 'error message'
    }
    """

    try:
        # Load and fix image
        img_array = fix_image(image_path)
        img_h, img_w = img_array.shape[:2]

        # Step 1: Detect ALL faces in the frame
        try:
            face_objs = DeepFace.extract_faces(
                img_path=img_array,
                detector_backend='opencv',
                enforce_detection=True,
                align=True
            )
        except Exception:
            # No faces detected
            return {
                'faces': [],
                'has_alert': False,
                'total_faces': 0,
                'dataset_count': len(set(f['name'] for f in load_dataset_encodings())),
                'error': None
            }

        if not face_objs:
            return {
                'faces': [],
                'has_alert': False,
                'total_faces': 0,
                'dataset_count': len(set(f['name'] for f in load_dataset_encodings())),
                'error': None
            }

        # Load dataset (from cache)
        known_faces = load_dataset_encodings()
        known_encodings = [f['encoding'] for f in known_faces]
        known_names = [f['name'] for f in known_faces]
        dataset_count = len(set(known_names)) if known_names else 0

        results = []
        has_alert = False

        for face_obj in face_objs:
            # Get bounding box
            region = face_obj.get('facial_area', {})
            box = {
                'x': int(region.get('x', 0)),
                'y': int(region.get('y', 0)),
                'w': int(region.get('w', 100)),
                'h': int(region.get('h', 100))
            }

            # Get embedding for this face
            try:
                face_img = face_obj.get('face')  # numpy array of cropped face
                if face_img is None:
                    continue

                # Convert face crop to uint8 if needed
                if face_img.dtype != np.uint8:
                    face_img = (face_img * 255).astype(np.uint8)

                # Save temp crop and get embedding
                import tempfile, uuid
                tmp_path = os.path.join(settings.MEDIA_ROOT, 'uploads', f'tmp_{uuid.uuid4().hex}.jpg')
                Image.fromarray(face_img).save(tmp_path)

                emb_result = DeepFace.represent(
                    img_path=tmp_path,
                    model_name='Facenet',
                    enforce_detection=False,
                    detector_backend='skip'
                )
                os.remove(tmp_path)
                face_emb = np.array(emb_result[0]['embedding'])

            except Exception as e:
                print(f"[WARNING] Could not embed face crop: {e}")
                continue

            # Match against dataset
            if not known_encodings:
                results.append({
                    'name': 'Unknown',
                    'status': 'alert',
                    'confidence': 0,
                    'box': box
                })
                has_alert = True
                continue

            similarities = [cosine_similarity(face_emb, k) for k in known_encodings]
            best_idx = int(np.argmax(similarities))
            best_score = similarities[best_idx]
            confidence = round(best_score * 100, 1)

            if best_score >= threshold:
                results.append({
                    'name': known_names[best_idx],
                    'status': 'safe',
                    'confidence': confidence,
                    'box': box
                })
            else:
                results.append({
                    'name': 'Unknown',
                    'status': 'alert',
                    'confidence': confidence,
                    'box': box
                })
                has_alert = True

        return {
            'faces': results,
            'has_alert': has_alert,
            'total_faces': len(results),
            'dataset_count': dataset_count,
            'error': None
        }

    except Exception as e:
        return {
            'faces': [],
            'has_alert': False,
            'total_faces': 0,
            'dataset_count': 0,
            'error': str(e)
        }


# Keep old single-face function for upload tab
def recognize_face(uploaded_image_path, threshold=0.72):
    """Single image recognition (used by upload tab)."""
    result = recognize_faces_in_frame(uploaded_image_path, threshold)

    if result['error']:
        return {'status': 'error', 'matched_name': None, 'confidence': None,
                'faces_found': 0, 'dataset_count': 0, 'message': result['error']}

    if not result['faces']:
        return {'status': 'no_face', 'matched_name': None, 'confidence': None,
                'faces_found': 0, 'dataset_count': result['dataset_count'],
                'message': 'No face detected. Please upload a clear front-facing photo.'}

    # Return worst case (if any unknown, flag alert)
    if result['has_alert']:
        unknown = next(f for f in result['faces'] if f['status'] == 'alert')
        return {'status': 'alert', 'matched_name': None, 'confidence': unknown['confidence'],
                'faces_found': result['total_faces'], 'dataset_count': result['dataset_count'],
                'message': f"Unknown person detected! {result['total_faces']} face(s) found."}

    first = result['faces'][0]
    names = ', '.join(set(f['name'] for f in result['faces']))
    return {'status': 'safe', 'matched_name': names, 'confidence': first['confidence'],
            'faces_found': result['total_faces'], 'dataset_count': result['dataset_count'],
            'message': f"Recognized: {names}"}