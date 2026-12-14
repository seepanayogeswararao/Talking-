# YOGI AI — Telugu + English Android voice chatbot

This starter project contains an Android app and a Python FastAPI backend using Google Gemini. The app supports typed chat, Android speech recognition, spoken answers, language selection (Auto/Telugu/English), and backend settings. It does not yet include a recorded-voice-clips library or voice cloning; Android TTS is used for generated answers.

## Deploy backend (Render)
Create a Web Service from this private GitHub repository. Root Directory: `backend`; Build Command: `pip install -r requirements.txt`; Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`.
Set environment variables on Render: `GEMINI_API_KEY` (from https://aistudio.google.com/), `APP_TOKEN` (your own long random secret), `PYTHON_VERSION` = `3.12.7`, and optionally `GEMINI_MODEL` = `gemini-2.5-flash`. Never commit API keys or `.env` files.

## Build APK
Push the whole project to the `main` branch. In GitHub, open Actions, run **Build YOGI AI debug APK**, then download artifact `YOGI-AI-debug-apk` and extract `app-debug.apk`.

## Connect app
Open YOGI AI > Settings. Enter the Render HTTPS URL and the same `APP_TOKEN` value. Select Auto/Telugu/English and save. Telugu speech depends on speech and TTS language data installed on the phone.

This is a debug build for personal testing, not a Play Store release. Check current free-tier limits for hosting and Gemini.
