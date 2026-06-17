# SportEase AI - Sports Equipment Rental Hub

SportEase AI is a software-only, web-based prototype for a Sports Equipment Rental Hub. It supports equipment storage tracking, rental requests, admin approval, returns, and an AI recommendation engine.

## Main Features
- User registration/login
- Equipment browsing and search
- AI equipment recommendation engine
- Rental request and admin approval
- Return and condition tracking
- Admin dashboard and simple reports

## AI Methodology
The recommendation module uses a hybrid approach:
1. Content-based filtering: matches user profile with equipment attributes.
2. Collaborative filtering: boosts items rented by users with similar interests.
3. Knowledge-based recommendation: supports new users using preferred sport, skill level, and budget.
4. Supervised ML scoring: a Decision Tree Regressor predicts suitability score from labelled rental/rating examples.

## How to run
1. Install Python 3.10 or above.
2. Open terminal in this folder.
3. Install dependencies:
   pip install -r requirements.txt
4. Run the app:
   streamlit run app.py

## Demo accounts
- User: afiq@student.edu / 123
- User: nurain@student.edu / 123
- Admin: admin@sportease.edu / admin123
