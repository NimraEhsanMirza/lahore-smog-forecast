# Put the dashboard online (free): Streamlit Community Cloud

You get a public link like `https://lahore-smog.streamlit.app` that your professor can open any time, without your laptop.

## 1. Put the project on GitHub
1. Create a free account at https://github.com and sign in.
2. Click **+** (top right) → **New repository**. Name it `lahore-smog-forecast`, choose **Public**, click **Create repository**.
3. On the new repository page click **uploading an existing file**.
4. Open your `smog_app` folder in File Explorer, select **everything inside it** (app.py, features.py, train_model.py,
   fetch_fires.py, requirements.txt, README.md, DEPLOY.md, and the `data` and `.streamlit` folders; leave out `models`, `results` and `__pycache__`)
   and drag it into the browser. Wait for all files to upload, then click **Commit changes**.
   - Do **not** upload `.streamlit/secrets.toml` if you created one (it holds your keys).
   - If `.streamlit` is hidden in File Explorer: View → Show → Hidden items.

## 2. Deploy
1. Go to https://share.streamlit.io and **sign in with GitHub**.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `your-username/lahore-smog-forecast` · Branch: `main` · Main file path: `app.py`.
4. Optional: choose a nice address under **App URL**, e.g. `lahore-smog`.
5. Open **Advanced settings** → Python version **3.12**. If you have keys, paste them in **Secrets**:
   ```
   WAQI_TOKEN = "your-aqicn-token"
   FIRMS_KEY = "your-nasa-firms-map-key"
   ```
6. Click **Deploy**. The first start takes 3–5 minutes: it installs the libraries and then trains the models on the server automatically (so they always match the server's library versions).

## 3. Update later
Upload changed files to the same GitHub repository (**Add file → Upload files**, replace) and the online app updates itself within a minute.

## Notes
- The online app sleeps after a few days without visitors; opening the link wakes it in about 30 seconds.
- The **live tracker** log is reset whenever the online app restarts. Keep using your laptop copy for a long-running record.
- Edit your name, university and supervisor at the top of `app.py` (the `PROJECT = {...}` block) before uploading.
