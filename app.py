import os
import face_recognition
import pickle
import cv2
import numpy as np
from flask import Flask, request, redirect, url_for, render_template, flash
from werkzeug.utils import secure_filename

# --- 1. FLASK SETUP & CONFIGURATION ---
app = Flask(__name__)

# Define file paths (relative to the app.py location)
UPLOAD_FOLDER = 'static/uploads' 
ENCODINGS_FILE = "encodings.pkl"
REGISTERED_FILE = "registered_users.txt"

# Flask Configuration
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SECRET_KEY'] = 'your_super_secure_key_12345' # MUST be set for flash messages
os.makedirs(UPLOAD_FOLDER, exist_ok=True) # Ensure the uploads folder exists

# --- 2. FACE RECOGNITION CONFIGURATION ---
DETECTION_METHOD = "hog" 
TOLERANCE = 0.5 
REGISTERED_STATUS = "Registered (Access Granted)"
NOT_REGISTERED_STATUS = "Not Registered (Access Denied)"


# Helper function to check file extension
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Helper function to load registered names from the text file (User-Friendly Config)
def load_registered_names(filepath):
    names = []
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            for line in f:
                name = line.strip()
                if name and not name.startswith('#'):
                    names.append(name)
    return names

# --- 3. THE CORE RECOGNITION LOGIC (from image_analyser.py) ---
def process_and_analyze_image(input_path, output_path):
    # Load Data
    try:
        with open(ENCODINGS_FILE, "rb") as f:
            data = pickle.loads(f.read())
    except Exception as e:
        print(f"Error loading encodings: {e}")
        return False

    REGISTERED_PERSON_NAMES = load_registered_names(REGISTERED_FILE)
    
    # Load Input Image
    image = cv2.imread(input_path)
    if image is None:
        return False # Image load failed

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Detect ALL Faces (Handles Group Pictures)
    boxes = face_recognition.face_locations(rgb, model=DETECTION_METHOD)
    encodings = face_recognition.face_encodings(rgb, boxes)
    statuses = []

    # Analyze Each Face
    for encoding in encodings:
        matches = face_recognition.compare_faces(data["encodings"], encoding, tolerance=TOLERANCE)
        identified_name = "Not Found" 

        if True in matches:
            matchedIdxs = [i for (i, b) in enumerate(matches) if b]
            
            # Use standard loop to correctly calculate counts (Fixes NameError)
            counts = {} 
            for i in matchedIdxs:
                matched_name = data["names"][i]
                counts[matched_name] = counts.get(matched_name, 0) + 1 

            identified_name = max(counts, key=counts.get)
            
        # Determine final status (Green/Red Logic)
        if identified_name in REGISTERED_PERSON_NAMES:
            final_status = REGISTERED_STATUS
        else:
            final_status = NOT_REGISTERED_STATUS
        
        statuses.append(final_status)

    # Draw Results on the Image
    for ((top, right, bottom, left), status) in zip(boxes, statuses):
        # Green for Registered (0, 255, 0), Red for Not Registered (0, 0, 255)
        color = (0, 255, 0) if status == REGISTERED_STATUS else (0, 0, 255) 
        
        # Draw bounding box
        cv2.rectangle(image, (left, top), (right, bottom), color, 2)
        
        # Draw status label above the box
        y = top - 15 if top - 15 > 15 else top + 15
        cv2.putText(image, status, (left, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    
    # Save the processed image to the static/uploads folder
    cv2.imwrite(output_path, image)
    return True


# --- 4. FLASK ROUTES ---
@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part in the request.')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No file selected.')
            return redirect(request.url)

        if file and allowed_file(file.filename):
            # 1. Save the input file temporarily with a secure, unique name
            filename = secure_filename(file.filename)
            input_filename = "input_" + filename
            input_filepath = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
            file.save(input_filepath)
            
            # 2. Process the image and save the result
            output_filename = "result_" + filename
            output_filepath = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
            
            if process_and_analyze_image(input_filepath, output_filepath):
                # 3. If successful, delete the temporary input file
                os.remove(input_filepath) 
                flash(f'Image "{filename}" analyzed successfully!', 'success')
                return render_template('index.html', filename=output_filename)
            else:
                flash("Error processing image. Check encodings.pkl file integrity.", 'error')
                return render_template('index.html', filename=None)
        
        flash('Invalid file type. Only JPG, JPEG, and PNG are allowed.', 'error')
        
    # For GET request, display the main page
    return render_template('index.html', filename=None)

if __name__ == '__main__':
    app.run(debug=True)