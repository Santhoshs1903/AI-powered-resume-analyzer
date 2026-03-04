from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)
CORS(app)  # Enable CORS so the frontend can access the backend

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/analyze', methods=['POST'])
def analyze_resume():
    if 'resume' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['resume']
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    try:
        df = pd.read_csv(file_path)

        # Check if required columns exist
        if 'Skills' not in df.columns or 'Resume' not in df.columns:
            return jsonify({'error': 'CSV must contain "Resume" and "Skills" columns.'}), 400

        job_description = """
        Looking for a Python Developer with experience in machine learning, data analysis,
        and natural language processing. Knowledge of TensorFlow and scikit-learn is a plus.
        """

        documents = df['Skills'].tolist() + [job_description]
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)

        similarity_scores = cosine_similarity(tfidf_matrix[:-1], tfidf_matrix[-1])
        df['Score'] = similarity_scores.flatten()
        df['Rank'] = df['Score'].rank(ascending=False, method='min')
        df_sorted = df.sort_values(by='Rank')

        top = df_sorted.iloc[0]
        result = {
            'name': top.get('Resume', 'Unknown'),
            'skills': top.get('Skills', ''),
            'experience': top.get('Experience', 'N/A') if 'Experience' in df.columns else 'N/A',
            'matchScore': f"{round(top['Score'] * 100, 2)}%"
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
