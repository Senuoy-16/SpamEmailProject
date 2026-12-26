import os
import pickle

from django.shortcuts import render
from django.conf import settings


# Load the trained model
MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    'model_detection',
    'spam_classifier.pkl'
)

with open(MODEL_PATH, 'rb') as file:
    classifier_data = pickle.load(file)

model = classifier_data['model']
tfidf = classifier_data['tfidf']



def home(request):
    return render(request, 'index.html')



def classify_email(request):

    if request.method == 'POST':

        email = request.POST.get('email', '').strip()

        if not email:
            return render(
                request,
                'index.html',
                {'error': 'Please enter an email!'}
            )

        # Transform email into numerical features
        email_vectorized = tfidf.transform([email])

        # Predict the category
        prediction = model.predict(email_vectorized)[0]

        if prediction == 1:
            result = 'Spam'
        else:
            result = 'Ham'

        context = {
            'email': email,
            'result': result,
        }

        return render(
            request,
            'output.html',
            context
        )

    return render(request, 'index.html')