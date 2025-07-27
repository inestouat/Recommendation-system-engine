import os
import uuid
import shutil
import logging
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename
from PIL import Image

# Import our clean logic classes
from logic.cv_logic import HolisticCVMatcher, MatcherConfig
from logic.glasses_logic import GlassesRecommender

# --- Basic App Setup ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_super_secret_key_change_this_later'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')

# --- Pre-load Models (Singleton Pattern) ---
print("Loading all models, please be patient...")
try:
    cv_matcher_instance = HolisticCVMatcher()
    glasses_recommender_instance = GlassesRecommender()
    print("All models loaded successfully!")
except Exception as e:
    print(f"FATAL: Could not load models. Error: {e}")

# Global storage for session data (in production, use Redis or database)
session_data = {}

# === ROUTE 1: The Homepage ===
@app.route('/')
def index():
    return render_template('home.html')

# === ROUTE 2: The CV Matcher Page ===
@app.route('/cv-matcher', methods=['GET', 'POST'])
def cv_matcher_page():
    if request.method == 'POST':
        jd_text = request.form.get('jd_text')
        uploaded_files = request.files.getlist('cv_files')
        
        # --- MODIFICATION 1 ---
        # Changed 'top_k' to 'rank_to' to match the form in the new HTML.
        rank_to = int(request.form.get('rank_to', 10))
        
        weights = {
            'must_have': float(request.form.get('w_must_have', 0.45)),
            'nice_to_have': float(request.form.get('w_nice_to_have', 0.15)),
            'embedding': float(request.form.get('w_embedding', 0.20)),
            'standards': float(request.form.get('w_standards', 0.20))
        }
        
        # Normalize weights
        total_weight = sum(weights.values())
        normalized_weights = {k: v / total_weight for k, v in weights.items()} if total_weight > 0 else weights

        if not jd_text or not uploaded_files or not uploaded_files[0].filename:
            flash('Job Description and at least one CV file are required!', 'error')
            return redirect(request.url)

        session_id = str(uuid.uuid4())
        temp_cv_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'cvs', session_id)
        os.makedirs(temp_cv_dir, exist_ok=True)
        
        # Save uploaded files
        for file in uploaded_files:
            if file.filename:
                filename = secure_filename(file.filename)
                file.save(os.path.join(temp_cv_dir, filename))

        results = []
        all_results = [] # Initialize to avoid reference before assignment errors
        db_path = f"./chroma_db_{session_id}"
        try:
            # Create matcher instance with new config
            config = MatcherConfig(weights=normalized_weights)
            matcher_for_session = HolisticCVMatcher(config=config, db_path=db_path)
            matcher_for_session.sync_cvs_with_chroma(str(temp_cv_dir))
            all_results = matcher_for_session.rank_cvs_with_rag(jd_text, retrieve_top_k=len(uploaded_files))
            
            # Store session data for dynamic weight updates
            session_data[session_id] = {
                'jd_text': jd_text,
                'temp_cv_dir': temp_cv_dir,
                'db_path': db_path,
                'all_results': all_results,
                'total_candidates': len(all_results)
            }
            
            # Return top K results based on 'rank_to' value
            results = all_results[:rank_to]
            
        except Exception as e:
            logging.error(f"Error during CV analysis: {e}", exc_info=True)
            flash(f"An error occurred during CV analysis: {e}", "error")
            results = []
        finally:
            # Don't clean up immediately - we need data for dynamic updates
            pass

        return render_template('cv_matcher.html', 
                             results=results, 
                             jd_text=jd_text, 
                             weights=weights,
                             rank_to=rank_to, # Pass the rank_to value back to the template
                             session_id=session_id,
                             total_candidates=len(all_results))

    else: # GET request
        default_weights = { 'must_have': 0.45, 'nice_to_have': 0.15, 'embedding': 0.20, 'standards': 0.20 }
        return render_template('cv_matcher.html', 
                             results=None, 
                             weights=default_weights,
                             rank_to=10, # Default value for the form
                             session_id=None,
                             total_candidates=0)

# === ROUTE 3: Dynamic Weight Update API ===
@app.route('/update-weights', methods=['POST'])
def update_weights():
    """API endpoint to update weights dynamically and recalculate scores"""
    try:
        data = request.json
        session_id = data.get('session_id')
        weights = data.get('weights', {})
        
        # --- MODIFICATION 2 ---
        # Changed 'top_k' to 'rank_to' for consistency with the form.
        rank_to = int(data.get('rank_to', 10))
        
        if not session_id or session_id not in session_data:
            return jsonify({'error': 'Invalid session'}), 400
        
        # Normalize weights
        total_weight = sum(weights.values())
        normalized_weights = {k: v / total_weight for k, v in weights.items()} if total_weight > 0 else weights
        
        # Get stored session data
        stored_data = session_data[session_id]
        jd_text = stored_data['jd_text']
        temp_cv_dir = stored_data['temp_cv_dir']
        db_path = stored_data['db_path']
        
        # Recalculate scores with new weights
        config = MatcherConfig(weights=normalized_weights)
        matcher_for_session = HolisticCVMatcher(config=config, db_path=db_path)
        
        # Re-rank with new weights
        all_results = matcher_for_session.rank_cvs_with_rag(jd_text, retrieve_top_k=stored_data['total_candidates'])
        results = all_results[:rank_to]
        
        # Update session data
        session_data[session_id]['all_results'] = all_results
        
        # Format results for JSON response
        formatted_results = []
        for i, cv in enumerate(results):
            formatted_results.append({
                'rank': i + 1,
                'filename': cv.filename,
                'standardized_score': cv.standardized_score,
                'seniority_level': cv.seniority_level,
                'semantic_score': cv.semantic_score,
                'standards_score': cv.standards_score,
                'must_have_score': cv.must_have_score,
                'nice_to_have_score': cv.nice_to_have_score,
                'found_skills': cv.found_skills,
                'missing_skills': cv.missing_skills
            })
        
        return jsonify({
            'success': True,
            'results': formatted_results,
            'total_candidates': len(all_results)
        })
        
    except Exception as e:
        logging.error(f"Error updating weights: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

# === ROUTE 4: Cleanup Session ===
@app.route('/cleanup-session', methods=['POST'])
def cleanup_session():
    """Clean up temporary files and session data"""
    try:
        data = request.json
        session_id = data.get('session_id')
        
        if session_id and session_id in session_data:
            stored_data = session_data[session_id]
            
            # Clean up temporary files
            if os.path.exists(stored_data['temp_cv_dir']):
                shutil.rmtree(stored_data['temp_cv_dir'], ignore_errors=True)
            if os.path.exists(stored_data['db_path']):
                shutil.rmtree(stored_data['db_path'], ignore_errors=True)
            
            # Remove session data
            del session_data[session_id]
        
        return jsonify({'success': True})
    except Exception as e:
        logging.error(f"Error cleaning up session: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/glasses-recommender', methods=['GET', 'POST'])
def glasses_recommender_page():
    # This block handles the form submission
    if request.method == 'POST':
        # 1. Check if an image file was actually uploaded
        if 'query_image' not in request.files or not request.files['query_image'].filename:
            flash('Please select an image file to upload.', 'error')
            return redirect(request.url)

        file = request.files['query_image']

        try:
            # 2. Create a unique and secure filename. This is crucial to prevent
            #    users from overwriting each other's files or uploading malicious filenames.
            #    This is much safer than just using the original filename.
            original_filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4().hex}_{original_filename}"

            # 3. Define a dedicated folder for glasses uploads and save the file
            #    This keeps uploads organized and separate from your CV uploads.
            upload_folder = os.path.join(app.config['UPLOAD_FOLDER'], 'glasses')
            os.makedirs(upload_folder, exist_ok=True)
            save_path = os.path.join(upload_folder, unique_filename)
            file.save(save_path)

            # 4. Get the slider value from the form
            visual_weight = float(request.form.get('visual_weight', 0.6))

            # 5. Open the SAVED image and run the recommendation logic
            with Image.open(save_path) as img:
                # Ensure image is in RGB format for the model
                rgb_img = img.convert("RGB")
                # Call the logic methods you defined in glasses_logic.py
                query_attrs = glasses_recommender_instance.analyze_query_image(rgb_img)
                recommendations = glasses_recommender_instance.find_and_rerank(rgb_img, query_attrs, visual_weight)

            # 6. CRITICAL: Prepare the RELATIVE path for use in the HTML template.
            #    The url_for('static', filename=...) function needs a path relative
            #    to the 'static' directory.
            uploaded_image_path_for_template = os.path.join('uploads', 'glasses', unique_filename).replace("\\", "/")

            # 7. Render the same page, but now with the results.
            #    Pass all necessary variables with the correct names.
            return render_template('glasses_recommender.html',
                                   recommendations=recommendations,
                                   query_attrs=query_attrs,
                                   uploaded_image_path=uploaded_image_path_for_template,
                                   weights={'visual': visual_weight})

        except Exception as e:
            logging.error(f"An error occurred during glasses recommendation: {e}", exc_info=True)
            flash(f"An unexpected error occurred: {e}", "error")
            return redirect(request.url)

    # This block handles the initial page load (GET request)
    else:
        # Set default values for the first time the page is loaded
        default_weights = {'visual': 0.6}
        return render_template('glasses_recommender.html',
                               recommendations=None,
                               query_attrs=None,
                               uploaded_image_path=None,
                               weights=default_weights)