from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt, ensure_csrf_cookie
from django.http import JsonResponse
from django.conf import settings
from .recognition import recognize_face, recognize_faces_in_frame, load_dataset_encodings
import os, uuid, base64, json


@ensure_csrf_cookie
def index(request):
    known_faces = load_dataset_encodings()
    unique_names = list(set(f['name'] for f in known_faces))
    return render(request, 'face_app/index.html', {
        'dataset_count': len(unique_names),
        'known_names': unique_names,
    })


def check_face(request):
    """Upload tab — single image check."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    if 'image' not in request.FILES:
        return JsonResponse({'error': 'No image uploaded'}, status=400)

    uploaded_file = request.FILES['image']
    upload_dir = settings.MEDIA_ROOT / 'uploads'
    upload_dir.mkdir(parents=True, exist_ok=True)
    ext = os.path.splitext(uploaded_file.name)[1].lower() or '.jpg'
    filename = f"{uuid.uuid4().hex}{ext}"
    filepath = upload_dir / filename

    with open(filepath, 'wb') as f:
        for chunk in uploaded_file.chunks():
            f.write(chunk)

    result = recognize_face(str(filepath))
    result['uploaded_image_url'] = f"/media/uploads/{filename}"
    return JsonResponse(result)


@csrf_exempt
def check_frame(request):
    """
    Live camera — receives base64 frame, detects ALL faces,
    returns list of faces with bounding boxes + names.
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    try:
        data = json.loads(request.body)
        image_data = data.get('image', '')
    except Exception:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)

    if not image_data:
        return JsonResponse({'error': 'No image data'}, status=400)

    # Decode base64
    try:
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
    except Exception:
        return JsonResponse({'error': 'Invalid base64'}, status=400)

    # Save temp file
    upload_dir = settings.MEDIA_ROOT / 'uploads'
    upload_dir.mkdir(parents=True, exist_ok=True)
    filename = f"frame_{uuid.uuid4().hex}.jpg"
    filepath = upload_dir / filename

    with open(filepath, 'wb') as f:
        f.write(image_bytes)

    result = recognize_faces_in_frame(str(filepath))

    # Cleanup
    try:
        os.remove(filepath)
    except Exception:
        pass

    return JsonResponse(result)


def dataset_info(request):
    known_faces = load_dataset_encodings()
    unique_names = list(set(f['name'] for f in known_faces))
    return JsonResponse({
        'total_people': len(unique_names),
        'names': sorted(unique_names),
        'total_embeddings': len(known_faces)
    })


def reload_dataset(request):
    """Force reload dataset cache."""
    load_dataset_encodings(force_reload=True)
    return JsonResponse({'status': 'reloaded'})